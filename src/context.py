"""
Formal context K = (G, M, I) and the lattice of disjunctive concepts.

A **disjunctive concept** (monotone Galois connection — what ``fcapy``
computes with ``is_monotone=True``) is a pair (A, B) with

    A = { g in G : g has at least one attribute of B }          (OR / disjunction)
    B = { m in M : every object that has m lies in A }

so the order is monotone:  B1 subset B2  <=>  A1 subset A2.  A larger intent is
a *more general* concept — it is activated by more objects.  This is exactly
the semantics of a neuron that fires when *any* of its input attributes is on.

Closed intents
--------------
Writing the second line as a closure test gives the enumeration rule used by
the ``direct`` algorithm:

    B is a disjunctive concept intent
        <=>  every attribute m outside B occurs in at least one object that
             has no attribute of B          (and B = M when B hits every row)

Lattice construction
--------------------
* ``direct`` (default) enumerates the candidate intents of size <= k and keeps
  the closed ones.  This yields exactly the **k-level diagram** (all concepts
  with intent size <= k) without ever building the full lattice, so it is safe
  for any |M| — the README warns that full-lattice algorithms become
  prohibitively slow beyond |M| ~ 20-30.
* ``Sofia`` / ``CbO`` compute the full monotone lattice through FCApy.  They
  are only used on small reference contexts, to verify the direct enumerator
  (``cross_validate_direct``) and to benchmark lattice algorithms
  (``benchmark_lattice_algorithms``).

Extents are stored as integer bit masks (bit g set <=> object g in the
extent), so extent sizes, class counts and unions are cheap word operations
even for diagrams with tens of thousands of concepts.
"""
from __future__ import annotations

import signal
import time
from dataclasses import dataclass
from itertools import combinations, islice
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LATTICE_ALGORITHMS = ("direct", "Sofia", "CbO")


# --------------------------------------------------------------------------- #
# Bit-mask helpers                                                             #
# --------------------------------------------------------------------------- #
def pack_bits(flags: np.ndarray) -> int:
    """Boolean vector -> integer bit mask (bit g set iff ``flags[g]``)."""
    packed = np.packbits(np.asarray(flags, dtype=bool), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def unpack_bits(mask: int, n: int) -> np.ndarray:
    """Integer bit mask -> sorted array of set-bit positions (< ``n``)."""
    if mask == 0:
        return np.zeros(0, dtype=np.int64)
    raw = mask.to_bytes((n + 7) // 8, "little")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    return np.flatnonzero(bits[:n]).astype(np.int64)


# --------------------------------------------------------------------------- #
# Concepts and the lattice                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class DisjunctiveConcept:
    """A disjunctive (monotone) concept with its class statistics.

    ``class_counts[c]`` = |{g in A : y_g = c}|  (the ``TP`` of class c),
    ``n_per_class[c]``   = |{g in G : y_g = c}|  (shared by all concepts).
    """

    index: int
    intent: FrozenSet[str]
    extent: int                       # bit mask over object positions
    class_counts: np.ndarray          # (K,)
    n_per_class: np.ndarray           # (K,)
    positive: int = 1                 # index of the positive class
    stability: float = float("nan")
    level: int = 0

    # -- sizes ------------------------------------------------------------ #
    @property
    def intent_size(self) -> int:
        return len(self.intent)

    @property
    def extent_size(self) -> int:
        return self.extent.bit_count()

    @property
    def n_classes(self) -> int:
        return len(self.class_counts)

    # -- per-class quality (README 'Concept Quality Metrics') --------------- #
    def purity(self, c: Optional[int] = None) -> float:
        """purity_c(C) = TP_c / |A|  (identical to precision_c under the
        README definitions, where FP = |A| - TP)."""
        c = self.positive if c is None else c
        return float(self.class_counts[c] / self.extent_size) if self.extent_size else 0.0

    def recall(self, c: Optional[int] = None) -> float:
        """recall_c(C) = TP_c / |G_c|  (also called support_c)."""
        c = self.positive if c is None else c
        n = int(self.n_per_class[c])
        return float(self.class_counts[c] / n) if n else 0.0

    def f1(self, c: Optional[int] = None) -> float:
        p, r = self.purity(c), self.recall(c)
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def weighted(self, alpha: float = 0.5, c: Optional[int] = None) -> float:
        """score_alpha(C) = alpha * precision_c + (1 - alpha) * recall_c."""
        return alpha * self.purity(c) + (1.0 - alpha) * self.recall(c)

    def best_f1(self) -> float:
        return max(self.f1(c) for c in range(self.n_classes))

    def best_purity(self) -> float:
        return max(self.purity(c) for c in range(self.n_classes))

    def best_class(self) -> int:
        return int(np.argmax(self.class_counts))

    # -- README aliases for the positive class ------------------------------ #
    @property
    def precision(self) -> float:
        return self.purity()

    @property
    def support(self) -> float:
        return self.recall()

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        return f"DisjunctiveConcept(#{self.index}, B={sorted(self.intent)}, |A|={self.extent_size})"


class DisjunctiveLattice:
    """A (possibly k-level-pruned) set of disjunctive concepts + the order."""

    def __init__(
        self,
        concepts: List[DisjunctiveConcept],
        attribute_names: Sequence[str],
        class_values: Sequence,
        n_objects: int,
        build_time_s: float = 0.0,
        algorithm: str = "direct",
        n_candidates: Optional[int] = None,
    ):
        self.concepts = concepts
        self.attribute_names = [str(a) for a in attribute_names]
        self.class_values = np.asarray(class_values)
        self.n_objects = int(n_objects)
        self.build_time_s = float(build_time_s)
        self.algorithm = algorithm
        self.n_candidates = n_candidates
        self.intent_index: Dict[FrozenSet[str], int] = {c.intent: i for i, c in enumerate(concepts)}
        self.positive = concepts[0].positive if concepts else len(self.class_values) - 1
        self._levels: Optional[np.ndarray] = None
        self._covering: Optional[List[Tuple[int, int]]] = None

    # -- container protocol -------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.concepts)

    def __getitem__(self, i: int) -> DisjunctiveConcept:
        return self.concepts[i]

    def __iter__(self):
        return iter(self.concepts)

    @property
    def n_attributes(self) -> int:
        return len(self.attribute_names)

    @property
    def n_classes(self) -> int:
        return len(self.class_values)

    def class_label(self, c: int) -> str:
        return str(self.class_values[c])

    # -- order ---------------------------------------------------------------- #
    def levels(self) -> np.ndarray:
        """Level of every concept (1-based, level = length of the longest chain
        of proper sub-concepts).  Concepts are stored by increasing intent
        size, so the size-1 subsets of a concept are always processed first."""
        if self._levels is None:
            level = np.zeros(len(self), dtype=int)
            for i, c in enumerate(self.concepts):
                best = 0
                for a in c.intent:
                    j = self.intent_index.get(c.intent - {a})
                    if j is not None and level[j] > best:
                        best = int(level[j])
                level[i] = best + 1
            self._levels = level
            for i, c in enumerate(self.concepts):
                c.level = int(level[i])
        return self._levels

    def level_sizes(self) -> Dict[int, int]:
        values, counts = np.unique(self.levels(), return_counts=True)
        return {int(v): int(n) for v, n in zip(values, counts)}

    def covering_pairs(self) -> List[Tuple[int, int]]:
        """Hasse edges ``(sub, super)`` in the closed-intent order.

        A cover in a closure system can differ by more than one attribute:
        intermediate subsets need not themselves be closed.  Enumerate the
        closed subsets of each intent and keep only its maximal proper closed
        subsets, rather than assuming every cover adds one attribute.
        """
        if self._covering is None:
            pairs: List[Tuple[int, int]] = []
            for j, super_concept in enumerate(self.concepts):
                closed_subsets = []
                attributes = sorted(super_concept.intent)
                for size in range(len(attributes)):
                    for subset in combinations(attributes, size):
                        intent = frozenset(subset)
                        i = self.intent_index.get(intent)
                        if i is not None:
                            closed_subsets.append((i, intent))
                for i, sub_intent in closed_subsets:
                    has_intermediate = any(
                        sub_intent < middle_intent < super_concept.intent
                        for _, middle_intent in closed_subsets
                    )
                    if not has_intermediate:
                        pairs.append((i, j))
            self._covering = pairs
        return self._covering

    # -- export --------------------------------------------------------------- #
    def to_frame(self, indices: Optional[Sequence[int]] = None) -> pd.DataFrame:
        """Concepts as a tidy table (intent, extent, per-class purity/recall/F1)."""
        idx = range(len(self)) if indices is None else indices
        rows = []
        for i in idx:
            c = self.concepts[i]
            row = {"index": i, "level": int(self.levels()[i]),
                   "intent": " | ".join(sorted(c.intent)), "intent_size": c.intent_size,
                   "extent_size": c.extent_size, "stability": c.stability}
            for k in range(self.n_classes):
                lab = self.class_label(k)
                row[f"purity_{lab}"] = c.purity(k)
                row[f"recall_{lab}"] = c.recall(k)
                row[f"f1_{lab}"] = c.f1(k)
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> Dict[str, object]:
        sizes = np.bincount([c.intent_size for c in self.concepts]) if len(self) else np.zeros(1)
        return {
            "algorithm": self.algorithm,
            "n_concepts": len(self),
            "n_by_intent_size": {int(s): int(n) for s, n in enumerate(sizes) if n},
            "level_sizes": self.level_sizes(),
            "n_covering_pairs": len(self.covering_pairs()),
            "n_attributes": self.n_attributes,
            "n_objects": self.n_objects,
            "n_candidates_enumerated": self.n_candidates,
            "build_time_s": self.build_time_s,
        }


# --------------------------------------------------------------------------- #
# Direct enumeration of the k-level diagram                                    #
# --------------------------------------------------------------------------- #
def _closed_intents_up_to_k(X: np.ndarray, k: int, chunk: int = 4096
                            ) -> Tuple[List[FrozenSet[int]], List[np.ndarray], int]:
    """All closed disjunctive intents of size 1..k and their (OR-)extents.

    ``X`` is the (n, m) 0/1 context.  Candidates are enumerated by size and
    tested in batches with matrix products (0/1 counts are exact in float32).
    Returns ``(intents, extent_rows, n_candidates)``.
    """
    n, m = X.shape
    Xt = np.ascontiguousarray(X.T)
    intents: List[FrozenSet[int]] = []
    extents: List[np.ndarray] = []
    n_candidates = 0
    for size in range(1, k + 1):
        it = combinations(range(m), size)
        while True:
            batch = list(islice(it, chunk))
            if not batch:
                break
            n_candidates += len(batch)
            C = np.zeros((len(batch), m), dtype=np.float32)
            cols = np.array(batch, dtype=np.int64).ravel()
            C[np.repeat(np.arange(len(batch)), size), cols] = 1.0
            hits = C @ Xt                                  # (b, n): #B-attributes per row
            disjoint = hits == 0                           # rows having no attribute of B
            has_disjoint = disjoint.any(axis=1)
            witnessed = np.zeros((len(batch), m), dtype=bool)
            if has_disjoint.any():
                witnessed[has_disjoint] = (disjoint[has_disjoint].astype(np.float32) @ X) > 0
            B = C > 0
            keep = np.where(has_disjoint, (witnessed == ~B).all(axis=1), B.all(axis=1))
            for bi in np.flatnonzero(keep):
                intents.append(frozenset(int(j) for j in batch[bi]))
                extents.append(hits[bi] > 0)
    return intents, extents, n_candidates


# --------------------------------------------------------------------------- #
# FCApy (full lattice) — verification / benchmarking on small contexts         #
# --------------------------------------------------------------------------- #
def fcapy_monotone_intents(X_bin: pd.DataFrame, algo: str = "CbO") -> set:
    """Intents of the full monotone concept lattice computed with FCApy.

    Only for small contexts: FCApy's algorithms build the complete lattice.
    """
    from fcapy.context import FormalContext
    from fcapy.lattice import ConceptLattice

    Xb = X_bin.astype(bool).copy()
    Xb.index = [f"g{i}" for i in range(len(Xb))]
    Xb.columns = [f"m{i}" for i in range(Xb.shape[1])]
    context = FormalContext.from_pandas(Xb)
    lattice = ConceptLattice.from_context(context, algo=algo, is_monotone=True)
    col = list(X_bin.columns)
    return {frozenset(col[int(m[1:])] for m in c.intent) for c in lattice}


def intents_up_to_k(found: set, max_intent_size: int) -> set:
    """Concepts of intent size 1..k of an FCApy lattice — exactly what
    ``direct`` enumerates (the empty-intent bottom concept is not part of the
    k-level diagram)."""
    return {s for s in found if 1 <= len(s) <= max_intent_size}


class _Timeout(Exception):
    pass


def _call_with_timeout(fn: Callable[[], object], seconds: Optional[float]):
    """Run ``fn`` under an alarm (POSIX main thread).  Returns (result, timed_out)."""
    if seconds is None or not hasattr(signal, "SIGALRM"):
        return fn(), False

    def _handler(signum, frame):  # pragma: no cover - signal handler
        raise _Timeout()

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn(), False
    except _Timeout:
        return None, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


# --------------------------------------------------------------------------- #
# Public entry points                                                          #
# --------------------------------------------------------------------------- #
def compute_disjunctive_lattice(
    X_bin: pd.DataFrame,
    y,
    max_intent_size: int = 3,
    min_extent_size: int = 1,
    positive_label=None,
    algorithm: str = "direct",
) -> DisjunctiveLattice:
    """Build the k-level diagram of disjunctive concepts of the train context.

    Parameters
    ----------
    X_bin:
        Binarized train split — rows are the objects ``G``, columns the
        binary attributes ``M`` (a True cell means ``(g, m) in I``).
    y:
        Train labels aligned with ``X_bin`` rows (used for concept quality).
    max_intent_size:
        ``k`` — maximum intent size of the k-level diagram.
    min_extent_size:
        Drop concepts supported by fewer objects.
    positive_label:
        Label of the positive class (default: the largest label).
    algorithm:
        ``'direct'`` (exact enumeration of the k-level diagram, any |M|) or
        ``'Sofia'`` / ``'CbO'`` (full lattice through FCApy, small |M| only).
    """
    if max_intent_size is None or int(max_intent_size) < 1:
        raise ValueError("max_intent_size (k) must be a positive integer")
    t0 = time.perf_counter()

    y = np.asarray(y)
    classes, n_per_class = np.unique(y, return_counts=True)
    positive_label = classes[-1] if positive_label is None else positive_label
    positive = int(np.flatnonzero(np.asarray(classes) == positive_label)[0])
    class_masks = [pack_bits(y == c) for c in classes]

    names = [str(c) for c in X_bin.columns]
    X = np.asarray(X_bin.values, dtype=np.float32)
    n = X.shape[0]
    k = int(max_intent_size)

    if algorithm == "direct":
        intent_ids, extent_rows, n_candidates = _closed_intents_up_to_k(X, k)
    elif algorithm in ("Sofia", "CbO"):
        found = fcapy_monotone_intents(X_bin, algorithm)
        intent_ids = [frozenset(names.index(a) for a in s) for s in found if 1 <= len(s) <= k]
        intent_ids.sort(key=lambda s: (len(s), sorted(s)))
        extent_rows, n_candidates = None, len(found)
    else:
        raise ValueError(f"Unknown lattice algorithm '{algorithm}' (use {LATTICE_ALGORITHMS})")

    concepts: List[DisjunctiveConcept] = []
    for pos, ids in enumerate(intent_ids):
        if extent_rows is not None:
            flags = extent_rows[pos]
        else:
            flags = np.zeros(n, dtype=bool)
            for j in ids:
                flags |= X[:, j] > 0
        extent = pack_bits(flags)
        if extent.bit_count() < min_extent_size:
            continue
        counts = np.array([(extent & cm).bit_count() for cm in class_masks], dtype=np.int64)
        concepts.append(DisjunctiveConcept(
            index=pos, intent=frozenset(names[j] for j in ids), extent=extent,
            class_counts=counts, n_per_class=n_per_class.astype(np.int64), positive=positive,
        ))
    concepts.sort(key=lambda c: (c.intent_size, sorted(c.intent)))
    for i, c in enumerate(concepts):
        c.index = i
    return DisjunctiveLattice(
        concepts, names, classes, n_objects=n,
        build_time_s=time.perf_counter() - t0, algorithm=algorithm, n_candidates=n_candidates,
    )


def top_correlated_attributes(X_bin: pd.DataFrame, y, n: int) -> List[str]:
    """The ``n`` binary attributes with the largest |point-biserial correlation|
    with the target (used to build small reference contexts)."""
    y = np.asarray(y, dtype=float)
    scores = {}
    for col in X_bin.columns:
        x = X_bin[col].to_numpy(dtype=float)
        if x.std() == 0 or y.std() == 0:
            scores[col] = 0.0
        else:
            scores[col] = abs(float(np.corrcoef(x, y)[0, 1]))
    return sorted(scores, key=scores.get, reverse=True)[:n]


def cross_validate_direct(X_bin: pd.DataFrame, y, max_intent_size: int = 3,
                          n_attributes: int = 6) -> Dict[str, float]:
    """Verify the direct enumerator against FCApy on a small reference context.

    On the ``n_attributes`` most target-correlated attributes (a context where
    the exact full-lattice algorithms still terminate) the k-level diagram
    produced by ``direct`` must coincide with the concepts of size <= k of the
    FCApy lattices.
    """
    cols = top_correlated_attributes(X_bin, y, n_attributes)
    X_small = X_bin[cols]
    direct = compute_disjunctive_lattice(X_small, y, max_intent_size=max_intent_size,
                                         min_extent_size=1, algorithm="direct")
    d_intents = {c.intent for c in direct.concepts}
    out: Dict[str, float] = {"n_attributes": X_small.shape[1],
                             "n_direct": float(len(d_intents)),
                             "t_direct_s": direct.build_time_s}
    for algo in ("Sofia", "CbO"):
        try:
            found, _ = _call_with_timeout(lambda a=algo: fcapy_monotone_intents(X_small, a), 120.0)
            small = intents_up_to_k(found, max_intent_size)  # type: ignore[arg-type]
            out[f"n_{algo}"] = float(len(small))
            out[f"match_{algo}"] = float(small == d_intents)
        except Exception:  # pragma: no cover - FCApy missing / interrupted
            out[f"n_{algo}"] = float("nan")
            out[f"match_{algo}"] = float("nan")
    return out


def benchmark_lattice_algorithms(
    X_bin: pd.DataFrame,
    y,
    max_intent_size: int = 3,
    sizes: Sequence[int] = (4, 6, 8, 10, 12),
    fcapy_sizes: Sequence[int] = (4, 6, 8),
    timeout_s: float = 20.0,
) -> pd.DataFrame:
    """Lattice-algorithm benchmark (README: 'the choice of lattice algorithm
    matters').

    For growing numbers of attributes (most target-correlated first) the table
    reports the time and the number of concepts found by the direct k-level
    enumerator and by FCApy's Sofia / CbO (full lattice, with a time limit).
    """
    order = top_correlated_attributes(X_bin, y, X_bin.shape[1])
    all_sizes = sorted(set(int(s) for s in sizes) | {X_bin.shape[1]})
    rows = []
    for s in all_sizes:
        Xs = X_bin[order[:s]]
        row: Dict[str, object] = {"n_attributes": s}
        t = time.perf_counter()
        direct = compute_disjunctive_lattice(Xs, y, max_intent_size=max_intent_size,
                                             min_extent_size=1, algorithm="direct")
        row["direct_time_s"] = time.perf_counter() - t
        d_intents = {c.intent for c in direct.concepts}
        row["direct_n_concepts_k"] = len(d_intents)
        for algo in ("Sofia", "CbO"):
            row[f"{algo.lower()}_n_concepts_full"] = np.nan
            row[f"{algo.lower()}_time_s"] = np.nan
            row[f"{algo.lower()}_attempted"] = s in fcapy_sizes
            row[f"{algo.lower()}_timed_out"] = None
            row[f"{algo.lower()}_covers_all_k"] = False
            if s not in fcapy_sizes:
                continue
            t = time.perf_counter()
            found, timed_out = _call_with_timeout(
                lambda a=algo: fcapy_monotone_intents(Xs, a), timeout_s)
            row[f"{algo.lower()}_timed_out"] = bool(timed_out)
            if timed_out or found is None:
                continue
            row[f"{algo.lower()}_time_s"] = time.perf_counter() - t
            found = set(found)  # type: ignore[arg-type]
            row[f"{algo.lower()}_n_concepts_full"] = len(found)
            small = intents_up_to_k(found, max_intent_size)
            if algo == "CbO":
                row["direct_equals_cbo_k"] = bool(small == d_intents)
            else:
                row[f"{algo.lower()}_covers_all_k"] = bool(d_intents <= small)
        rows.append(row)
    return pd.DataFrame(rows)
