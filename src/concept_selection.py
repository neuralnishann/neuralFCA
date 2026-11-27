"""
Concept-quality metrics and greedy top-N selection (N <= 30).

Metrics per concept C = (A, B) and class c (README 'Concept Quality Metrics'):

    purity_c(C)    = TP / |A|                  (= precision_c, since FP = |A| - TP)
    support_c(C)   = TP / |G_c|                (= recall_c, since FN = |G_c| - TP)
    f1_c(C)        = harmonic mean of purity_c and recall_c
    weighted       = alpha * precision_c + (1 - alpha) * recall_c,  alpha in [0, 1]
    stability      = delta-stability (Kuznetsov & Makhalova, 2018)

Selection (``select_concepts``) is a greedy procedure under the README
constraints — max intent size k, min support, min purity and the top-N budget
(N <= 30) — with two strategies:

* ``"topn"``      — rank by the quality metric and take the best N (README
                    baseline);
* ``"diverse"``   — diversity-aware greedy: at every step pick the concept
                    maximising ``quality - redundancy * max Jaccard(extents)``
                    with the already selected concepts (the project's improved
                    selection: the plain top-N is dominated by nested,
                    near-duplicate concepts).

Both strategies end with a *coverage pass* that adds concepts until every
training object activates at least one selected concept (or the budget is
exhausted), as required by the Neural FCA construction.

One-sided vs two-sided scores: the README defines the metrics for a class c.
``f1`` / ``purity`` / ``weighted`` score a concept as a classifier of the
*positive* class only, so a concept that is a strong indicator of the
*negative* class (e.g. purity 0.12) is never selected.  The ``*_any`` variants
take the best class into account (``f1_any = max_c f1_c``) so that evidence
for both classes enters the network.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .context import DisjunctiveConcept, DisjunctiveLattice, unpack_bits

MAX_CONCEPTS = 30                       # README: top-N budget, N <= 30
SELECTION_METRICS = ("f1", "f1_any", "purity", "purity_any",
                     "weighted", "weighted_any", "stability")


# --------------------------------------------------------------------------- #
# Delta-stability                                                              #
# --------------------------------------------------------------------------- #
def stability_index(concept: DisjunctiveConcept, X_bin: np.ndarray,
                    n_samples: int = 128, random_state: int = 0) -> float:
    """Monte-Carlo estimate of the stability of a disjunctive concept.

    For a classical concept C = (A, B) the stability index is the probability
    that a random subset X of the extent generates C, i.e. gamma(X) = C
    (Kuznetsov & Makhalova, 2018); a concept is called delta-stable when the
    share of such subsets is at least delta.

    A disjunctive concept (A, B) is the dual of the classical concept
    (G \\ A, B) of the complemented context, and a sub-extent X of that dual
    extent generates it iff every attribute *outside* B occurs in some object
    of X.  Hence::

        stability(C) = P[ a random half of the objects OUTSIDE A still
                         contains a supporter of every attribute not in B ]

    which is estimated here by sampling.  A stable concept is robustly
    separated from the top of the lattice (its "outside" attributes are
    supported by many objects); an unstable one hinges on a few objects.
    """
    n, m = X_bin.shape
    inside = unpack_bits(concept.extent, n)
    outside_rows = np.flatnonzero(~np.isin(np.arange(n), inside))
    if len(outside_rows) == 0:            # A = G: only the top concept exists
        return float(concept.intent_size == m)
    inside_attrs = X_bin[inside].any(axis=0) if len(inside) else np.zeros(m, dtype=bool)
    target = ~inside_attrs                 # attributes that must be witnessed
    if not target.any():
        return 1.0
    rng = np.random.default_rng(random_state)
    keep = (rng.random((n_samples, len(outside_rows))) < 0.5).astype(np.float32)
    hit = (keep @ X_bin[outside_rows].astype(np.float32)) > 0
    return float(hit[:, target].all(axis=1).mean())


def annotate_stability(lattice: DisjunctiveLattice, X_bin, n_samples: int = 128,
                       random_state: int = 0) -> DisjunctiveLattice:
    """Fill ``concept.stability`` for every concept (in place)."""
    X = np.asarray(X_bin, dtype=bool)
    for i, con in enumerate(lattice.concepts):
        con.stability = stability_index(con, X, n_samples=n_samples,
                                        random_state=random_state + i)
    return lattice


# --------------------------------------------------------------------------- #
# Scores                                                                       #
# --------------------------------------------------------------------------- #
def parse_metric(metric: str, default_alpha: float = 0.5) -> Tuple[str, float]:
    """``"weighted@0.25"`` -> ``("weighted", 0.25)``; plain names keep the default."""
    if "@" in metric:
        name, alpha = metric.split("@", 1)
        return name.strip().lower(), float(alpha)
    return metric.strip().lower(), default_alpha


def concept_score(con: DisjunctiveConcept, metric: str = "f1", alpha: float = 0.5) -> float:
    """Quality score of an annotated concept for the chosen metric."""
    name, alpha = parse_metric(metric, alpha)
    if name == "f1":
        return con.f1(con.positive)
    if name == "f1_any":
        return con.best_f1()
    if name == "purity":
        return con.purity(con.positive)
    if name == "purity_any":
        return con.best_purity()
    if name == "weighted":
        return con.weighted(alpha, con.positive)
    if name == "weighted_any":
        return max(con.weighted(alpha, c) for c in range(con.n_classes))
    if name == "stability":
        return 0.0 if np.isnan(con.stability) else float(con.stability)
    raise ValueError(f"Unknown selection metric '{metric}' (use {SELECTION_METRICS})")


def _jaccard(a: int, b: int) -> float:
    union = (a | b).bit_count()
    return (a & b).bit_count() / union if union else 0.0


# --------------------------------------------------------------------------- #
# Greedy selection                                                             #
# --------------------------------------------------------------------------- #
def select_concepts(
    lattice: DisjunctiveLattice,
    metric: str = "f1",
    top_n: int = MAX_CONCEPTS,
    alpha: float = 0.5,
    min_support: float = 0.0,
    min_purity: float = 0.0,
    max_intent_size: Optional[int] = None,
    min_extent_size: int = 1,
    strategy: str = "topn",
    redundancy: float = 0.5,
    require_coverage: bool = True,
) -> List[int]:
    """Greedy selection of at most ``top_n`` (<= 30) concepts.

    Steps:
      1. filter by the constraints (min support / purity, intent size <= k,
         min extent);
      2. rank by the quality metric (ties: smaller intent first);
      3. ``"topn"``: take the first ``top_n``;
         ``"diverse"``: sequentially add the concept maximising
         ``score - redundancy * max Jaccard(extent, selected)``;
      4. coverage pass: while some training object is not covered and the
         budget allows, add the concept covering the most new objects.

    Returns concept indices in selection order.
    """
    if top_n > MAX_CONCEPTS:
        raise ValueError(f"The README budget is N <= {MAX_CONCEPTS} concepts (got {top_n})")
    if strategy not in ("topn", "diverse"):
        raise ValueError("strategy must be 'topn' or 'diverse'")

    candidates: List[int] = []
    for i, con in enumerate(lattice.concepts):
        if max_intent_size is not None and con.intent_size > max_intent_size:
            continue
        if con.support < min_support or con.purity() < min_purity:
            continue
        if con.extent_size < min_extent_size:
            continue
        candidates.append(i)
    score = {i: concept_score(lattice[i], metric, alpha) for i in candidates}
    ranked = sorted(candidates, key=lambda i: (-score[i], lattice[i].intent_size, i))

    if strategy == "topn" or redundancy == 0.0:
        selected = ranked[:top_n]
    else:
        pool = ranked[: max(10 * top_n, 200)]      # diversity search space
        selected: List[int] = []
        while len(selected) < top_n:
            best, best_value = None, -np.inf
            for i in pool:
                if i in selected:
                    continue
                overlap = max((_jaccard(lattice[i].extent, lattice[j].extent)
                               for j in selected), default=0.0)
                value = score[i] - redundancy * overlap
                if value > best_value + 1e-12:
                    best, best_value = i, value
            if best is None:
                break
            selected.append(best)

    if require_coverage and selected:
        full = (1 << lattice.n_objects) - 1
        covered = 0
        for i in selected:
            covered |= lattice[i].extent
        chosen = set(selected)
        while covered != full and len(selected) < top_n:
            uncovered = full & ~covered
            best, best_gain = None, 0
            for i in candidates:
                if i in chosen:
                    continue
                gain = (lattice[i].extent & uncovered).bit_count()
                if gain > best_gain or (gain == best_gain and best is not None
                                        and score[i] > score[best]):
                    best, best_gain = i, gain
            if best is None:
                break
            selected.append(best)
            chosen.add(best)
            covered |= lattice[best].extent
    return selected


# README name kept as an alias
select_top_concepts = select_concepts


def coverage_report(lattice: DisjunctiveLattice, selected: Sequence[int]) -> Dict[str, float]:
    """Architecture-level metrics (README): training-set coverage by the
    selected concepts and their average extent size."""
    union, sizes = 0, []
    for i in selected:
        union |= lattice[i].extent
        sizes.append(lattice[i].extent_size)
    return {
        "n_selected": float(len(selected)),
        "coverage": union.bit_count() / lattice.n_objects if lattice.n_objects else 0.0,
        "n_uncovered": float(lattice.n_objects - union.bit_count()),
        "avg_extent_size": float(np.mean(sizes)) if sizes else 0.0,
    }


def interpretability_proxies(lattice: DisjunctiveLattice, selected: Sequence[int]) -> Dict[str, float]:
    """Cheap proxies of how readable a set of concept neurons is."""
    if not len(selected):
        return {"avg_intent_size": 0.0, "avg_max_purity": 0.0, "frac_clean": 0.0,
                "avg_pairwise_jaccard": 0.0, "n_attributes_used": 0.0}
    cons = [lattice[i] for i in selected]
    pairs = [(a.extent, b.extent) for p, a in enumerate(cons) for b in cons[p + 1:]]
    return {
        "avg_intent_size": float(np.mean([c.intent_size for c in cons])),
        "avg_max_purity": float(np.mean([c.best_purity() for c in cons])),
        "frac_clean": float(np.mean([c.best_purity() >= 0.7 for c in cons])),
        "avg_pairwise_jaccard": float(np.mean([_jaccard(a, b) for a, b in pairs])) if pairs else 0.0,
        "n_attributes_used": float(len(set().union(*(c.intent for c in cons)))),
    }


def selection_frame(lattice: DisjunctiveLattice, selected: Sequence[int],
                    metric: str = "f1", alpha: float = 0.5) -> pd.DataFrame:
    """The selected concepts in selection order with their quality scores."""
    frame = lattice.to_frame(selected)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    frame["score"] = [concept_score(lattice[i], metric, alpha) for i in selected]
    return frame
