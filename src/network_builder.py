"""
Neural FCA network: hidden neurons = disjunctive concepts, edges = covering
relation, semantic (conditional-probability) weight initialisation.

Architecture (Kuznetsov et al., 2017; README 'Disjunctive Concepts and the
Network Architecture')::

    layer 0      one input neuron per binary attribute m in M
    layer l >= 1 one hidden neuron per selected concept of level l
    output       one neuron per class

Edges
-----
    attribute m  -> concept C        for every m in intent(C)
    concept C_i  -> concept C_j      whenever C_i is covered by C_j among the
                                     selected concepts (covering relation)
    concept C    -> class k          for every class

A concept's *level* is 1 + the maximal level of its selected sub-concepts, so
the hidden layers follow the covering relation of the selected k-level
diagram (a chain B1 < B2 < B3 of nested intents gives three layers).  A
disjunctive concept fires when *any* of its intent attributes is on, which is
exactly the attribute wiring above.

Semantic weight initialisation (README)
---------------------------------------
    w(m -> C)        = P(C | m) = |A_C & G_m| / |G_m| = 1     (m in B_C)
    w(C_i -> C_j)    = |A_j| / |A_i|                          (C_i covered by C_j)
    w(C -> class k)  = purity_k(C) = |{g in A_C : y_g = k}| / |A_C)

For disjunctive concepts A_i is a subset of A_j, so the README ratio is >= 1:
it is a *generality ratio* (how many times more general C_j is).  Its
reciprocal |A_i| / |A_j| in (0, 1] is the conditional probability
P(C_i | C_j); it is available as ``init_scheme="condprob_normalized"`` and is
compared empirically with the README scheme.  ``init_scheme="random"`` puts
U(0, 1) weights on the very same edges (same sign and scale, no semantics).

Modification (README 'Excellent solution'): with ``attention_head=True`` the
:class:`~src.layers.ConceptAttentionHead` re-weights the concept contributions
per object; the plain output layer is the standard architecture.

Differences from the course reference ``neural_lib62.py``: raw logits are fed
to ``CrossEntropyLoss`` (the reference stacked Softmax *and* CrossEntropy,
which normalises twice); conditional probabilities come from real extents;
no dependency on ``sparselinear``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from .concept_selection import MAX_CONCEPTS
from .context import DisjunctiveLattice
from .evaluation import compute_metrics
from .layers import ConceptAttentionHead, MaskedSparseLinear

NONLINEARITY_FACTORIES = {
    "sigmoid": lambda: nn.Sigmoid(),
    "relu": lambda: nn.ReLU(),
    "gelu": lambda: nn.GELU(),
    "tanh": lambda: nn.Tanh(),
    "softmax": lambda: nn.Softmax(dim=1),   # concepts of a layer compete
}
INIT_SCHEMES = ("condprob", "condprob_normalized", "random")


# --------------------------------------------------------------------------- #
# Concept neurons                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class ConceptSpec:
    """A concept neuron: its lattice identity and its place in the network."""

    concept_index: int          # index into ``lattice.concepts``
    intent: FrozenSet[str]
    level: int                  # hidden layer (1-based)
    position: int               # position inside its layer
    flat_index: int             # position in the concatenated concept vector
    extent_size: int
    purities: Tuple[float, ...]
    sub_concepts: Tuple[int, ...]   # flat indices of the covering sub-concepts
    label: str                      # attributes not already covered by sub-concepts

    @property
    def name(self) -> str:
        return f"C{self.flat_index + 1}"

    @property
    def intent_text(self) -> str:
        return " | ".join(sorted(self.intent))


def build_concept_specs(lattice: DisjunctiveLattice, selected: Sequence[int]) -> List[ConceptSpec]:
    """Order selected concepts by the Hasse diagram of their induced subposet.

    Selected concepts can be separated by more than one attribute, and closed
    intermediate intents may be absent from the selected set.  Compute covers
    by intent inclusion over the selected concepts instead of assuming a cover
    always removes one attribute.
    """
    cons = sorted((lattice[i] for i in selected), key=lambda c: (c.intent_size, sorted(c.intent)))
    pos_of = {c.intent: p for p, c in enumerate(cons)}
    level: List[int] = []
    covering: List[Tuple[int, ...]] = []
    for c in cons:       # ascending intent size -> sub-concepts come first
        proper_selected_subsets = []
        attributes = sorted(c.intent)
        for size in range(len(attributes)):
            for subset in combinations(attributes, size):
                intent = frozenset(subset)
                if intent in pos_of:
                    proper_selected_subsets.append((pos_of[intent], intent))
        subs = tuple(
            p for p, sub_intent in proper_selected_subsets
            if not any(sub_intent < middle < c.intent
                       for _, middle in proper_selected_subsets)
        )
        covering.append(subs)
        level.append(1 + max((level[s] for s in subs), default=0))
    order = sorted(range(len(cons)), key=lambda p: (level[p], sorted(cons[p].intent)))
    flat_of = {p: f for f, p in enumerate(order)}
    specs: List[ConceptSpec] = []
    used: Dict[int, int] = {}
    for p in order:
        c = cons[p]
        position = used.get(level[p], 0)
        used[level[p]] = position + 1
        if covering[p]:
            new_attrs = set(c.intent) - set().union(*(cons[s].intent for s in covering[p]))
        else:
            new_attrs = set(c.intent)
        specs.append(ConceptSpec(
            concept_index=c.index, intent=c.intent, level=level[p], position=position,
            flat_index=flat_of[p], extent_size=c.extent_size,
            purities=tuple(c.purity(k) for k in range(lattice.n_classes)),
            sub_concepts=tuple(flat_of[s] for s in covering[p]),
            label=" | ".join(sorted(new_attrs)),
        ))
    return specs


# --------------------------------------------------------------------------- #
# The network                                                                  #
# --------------------------------------------------------------------------- #
class ConceptNetwork(nn.Module):
    """Concept-structured sparse network built from a disjunctive lattice."""

    def __init__(
        self,
        lattice: DisjunctiveLattice,
        selected: Sequence[int],
        class_labels: Optional[Sequence[str]] = None,
        nonlinearity: str = "sigmoid",
        init_scheme: str = "condprob",
        attention_head: bool = False,
        attributes: Optional[Sequence[str]] = None,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(int(seed))
        if not 0 < len(selected) <= MAX_CONCEPTS:
            raise ValueError(f"select between 1 and {MAX_CONCEPTS} concepts (got {len(selected)})")
        if nonlinearity not in NONLINEARITY_FACTORIES:
            raise ValueError(f"nonlinearity must be one of {list(NONLINEARITY_FACTORIES)}")
        if init_scheme not in INIT_SCHEMES:
            raise ValueError(f"init_scheme must be one of {INIT_SCHEMES}")

        self.seed = int(seed)
        self.init_scheme = init_scheme
        self.nonlinearity_name = nonlinearity
        self.attention_head = bool(attention_head)
        self.lattice_summary = lattice.summary()

        self.class_values = np.asarray(lattice.class_values)
        self.n_classes = len(self.class_values)
        self.positive_class = int(lattice.positive)
        self.class_labels = tuple(str(v) for v in (class_labels or self.class_values))

        self.attributes = tuple(sorted(str(a) for a in
                                       (attributes if attributes is not None else lattice.attribute_names)))
        self.attr_index = {a: i for i, a in enumerate(self.attributes)}

        self.specs: List[ConceptSpec] = build_concept_specs(lattice, selected)
        self.n_levels = max(s.level for s in self.specs)
        self.level_sizes = [sum(1 for s in self.specs if s.level == lv)
                            for lv in range(1, self.n_levels + 1)]
        self.layers = self._build_layers()
        self.head = self._build_head()
        self._initialize_weights(lattice)

        self.history: Dict[str, list] = {}
        self.train_time_s = 0.0
        self.n_epochs_run = 0
        # optional decision threshold on the positive-class probability (set
        # by ``tune_threshold``); when set, predict/evaluate threshold at it
        self.decision_threshold_: Optional[float] = None

    # ------------------------------------------------------------------ #
    # Construction                                                       #
    # ------------------------------------------------------------------ #
    def _build_layers(self) -> nn.ModuleList:
        """Layer ``l`` reads ``concat(x, h_1, ..., h_{l-1})`` so that every
        covering sub-concept (at any lower level) can feed a concept."""
        blocks = nn.ModuleList()
        n_before = 0
        for lv in range(1, self.n_levels + 1):
            here = [s for s in self.specs if s.level == lv]
            edges = [(self.attr_index[m], s.position) for s in here for m in s.intent]
            edges += [(len(self.attributes) + sub, s.position) for s in here for sub in s.sub_concepts]
            blocks.append(nn.Sequential(
                MaskedSparseLinear(len(self.attributes) + n_before, len(here), edges),
                NONLINEARITY_FACTORIES[self.nonlinearity_name](),
            ))
            n_before += len(here)
        return blocks

    def _build_head(self) -> nn.Module:
        n = len(self.specs)
        connectivity = [(c, k) for c in range(n) for k in range(self.n_classes)]
        if self.attention_head:
            return ConceptAttentionHead(n, self.n_classes, connectivity)
        return MaskedSparseLinear(n, self.n_classes, connectivity)

    def _initialize_weights(self, lattice: DisjunctiveLattice) -> None:
        """Semantic initialisation from real extents / purities (or random)."""
        extent_of = {c.index: c.extent_size for c in lattice.concepts}
        generator = torch.Generator().manual_seed(self.seed)
        with torch.no_grad():
            for lv, block in enumerate(self.layers, start=1):
                lin = block[0]
                if self.init_scheme == "random":
                    lin.weight.copy_(torch.rand(lin.weight.shape, generator=generator) * lin.mask)
                    continue
                values: Dict[Tuple[int, int], float] = {}
                for s in [x for x in self.specs if x.level == lv]:
                    for m in s.intent:                       # P(C | m) = 1
                        values[(self.attr_index[m], s.position)] = 1.0
                    for sub in s.sub_concepts:              # README ratio |A_j| / |A_i|
                        a_i = extent_of[self.specs[sub].concept_index]
                        a_j = extent_of[s.concept_index]
                        ratio = a_j / a_i if self.init_scheme == "condprob" else a_i / a_j
                        values[(len(self.attributes) + sub, s.position)] = float(ratio)
                lin.set_edge_weights(values)
            projection = self._projection()
            if self.init_scheme == "random":
                projection.weight.copy_(torch.rand(projection.weight.shape, generator=generator)
                                        * projection.mask)
            else:
                projection.set_edge_weights({(s.flat_index, k): float(s.purities[k])
                                             for s in self.specs for k in range(self.n_classes)})

    def _projection(self) -> MaskedSparseLinear:
        return self.head.projection if self.attention_head else self.head  # type: ignore[return-value]

    # ------------------------------------------------------------------ #
    # Forward                                                             #
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = []
        for block in self.layers:
            inp = x if not hidden else torch.cat([x] + hidden, dim=1)
            hidden.append(block(inp))
        return self.head(torch.cat(hidden, dim=1))

    def _tensor(self, X_bin: pd.DataFrame) -> torch.Tensor:
        missing = set(self.attributes) - set(X_bin.columns)
        if missing:
            raise ValueError(f"X_bin lacks attribute columns: {sorted(missing)}")
        return torch.as_tensor(X_bin[list(self.attributes)].to_numpy(dtype=np.float32))

    def encode_targets(self, y) -> np.ndarray:
        return np.searchsorted(self.class_values, np.asarray(y))

    # ------------------------------------------------------------------ #
    # Training                                                            #
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X_bin: pd.DataFrame,
        y,
        n_epochs: int = 3000,
        lr: float = 1e-2,
        weight_decay: float = 0.0,
        seed: Optional[int] = None,
        eval_sets: Optional[Dict[str, Tuple[pd.DataFrame, pd.Series]]] = None,
        checkpoints: Sequence[int] = (),
        verbose: bool = False,
        class_weight: Optional[str] = None,
    ) -> Dict[str, list]:
        """Full-batch Adam training with CrossEntropyLoss on the raw logits.

        ``class_weight="balanced"`` weights the classes inverse to their
        frequency (pushes recall on the minority class — useful when F1 on
        that class is the target metric).
        ``eval_sets`` maps a name (e.g. ``"val"``, ``"test"``) to a binarized
        frame + labels that are evaluated alongside the training loss;
        ``checkpoints`` lists epochs at which a full record is stored in
        ``history["checkpoints"]`` (used for the convergence studies).
        """
        if seed is not None:
            torch.manual_seed(int(seed))
        x = self._tensor(X_bin)
        target = torch.as_tensor(self.encode_targets(y), dtype=torch.long)
        sets = {name: (self._tensor(frame), np.asarray(labels))
                for name, (frame, labels) in (eval_sets or {}).items()}
        marks = sorted({int(c) for c in checkpoints})
        every = max(1, n_epochs // 50)

        if class_weight == "balanced":
            # inverse-frequency class weights: pushes recall on the minority class
            counts = np.bincount(target.numpy(), minlength=self.n_classes)
            w = len(target) / (self.n_classes * np.maximum(counts, 1))
            loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(w, dtype=torch.float32))
        else:
            loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        history: Dict[str, list] = {"epoch": [], "loss": [], "acc": [], "checkpoints": []}
        for name in sets:
            history[f"{name}_loss"], history[f"{name}_f1"] = [], []

        t0 = time.perf_counter()
        for epoch in range(1, n_epochs + 1):
            optimizer.zero_grad()
            logits = self(x)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()

            if epoch == 1 or epoch % every == 0 or epoch in marks:
                with torch.no_grad():
                    record = {"epoch": epoch, "train_loss": float(loss),
                              "train_acc": float((logits.argmax(1) == target).float().mean())}
                    history["epoch"].append(epoch)
                    history["loss"].append(record["train_loss"])
                    history["acc"].append(record["train_acc"])
                    for name, (xs, ys) in sets.items():
                        m = self._evaluate_tensor(xs, ys)
                        history[f"{name}_loss"].append(m["log_loss"])
                        history[f"{name}_f1"].append(m["f1"])
                        record[f"{name}_loss"] = m["log_loss"]
                        record[f"{name}_f1"] = m["f1"]
                        record[f"{name}_acc"] = m["accuracy"]
                        record[f"{name}_roc_auc"] = m["roc_auc"]
                    if epoch in marks:
                        history["checkpoints"].append(record)
            if verbose and epoch % max(1, n_epochs // 10) == 0:
                print(f"  epoch {epoch:5d}/{n_epochs}  loss={float(loss):.4f}")
        self.train_time_s = time.perf_counter() - t0
        self.n_epochs_run = int(n_epochs)
        self.history = history
        return history

    # ------------------------------------------------------------------ #
    # Prediction / evaluation                                             #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def logits(self, X_bin: pd.DataFrame) -> np.ndarray:
        return self(self._tensor(X_bin)).numpy()

    def predict_proba(self, X_bin: pd.DataFrame) -> np.ndarray:
        return torch.softmax(torch.as_tensor(self.logits(X_bin)), dim=1).numpy()

    def _labels(self, logits: np.ndarray) -> np.ndarray:
        """Class labels: plain argmax, or — when a decision threshold was
        tuned (binary problems) — the thresholded positive-class probability."""
        if self.decision_threshold_ is not None and self.n_classes == 2:
            proba = torch.softmax(torch.as_tensor(logits), dim=1).numpy()
            return self.class_values[(proba[:, self.positive_class]
                                      >= self.decision_threshold_).astype(int)]
        return self.class_values[logits.argmax(axis=1)]

    def predict(self, X_bin: pd.DataFrame):
        """Predicted class *labels* (the original target values)."""
        return self._labels(self.logits(X_bin))

    def predict_score(self, X_bin: pd.DataFrame) -> np.ndarray:
        """Probability of the positive class (for ROC-AUC)."""
        return self.predict_proba(X_bin)[:, self.positive_class]

    @torch.no_grad()
    def tune_threshold(self, X_bin: pd.DataFrame, y, metric: str = "f1",
                       grid: Optional[Sequence[float]] = None) -> float:
        """Tune the positive-class probability threshold on the given data and
        store it on the network (every later predict()/evaluate() then
        thresholds at it).  Binary problems only.

        The data must be a held-out/validation split — tuning the threshold on
        training data would overfit the operating point."""
        if self.n_classes != 2:
            raise ValueError("threshold tuning is defined for binary problems only")
        from sklearn.metrics import accuracy_score, f1_score
        if grid is None:
            grid = np.linspace(0.05, 0.95, 91)
        proba = self.predict_proba(X_bin)[:, self.positive_class]
        y = np.asarray(y)
        score_fn = (lambda p: f1_score(y, p, zero_division=0)) if metric == "f1" \
            else (lambda p: accuracy_score(y, p))
        best_t, best = 0.5, -1.0
        for t in grid:
            score = score_fn(self.class_values[(proba >= t).astype(int)])
            if score > best:
                best_t, best = float(t), score
        self.decision_threshold_ = best_t
        return best_t

    def evaluate(self, X_bin: pd.DataFrame, y) -> Dict:
        """All classification metrics of the README protocol."""
        return self._evaluate_tensor(self._tensor(X_bin), np.asarray(y))

    @torch.no_grad()
    def _evaluate_tensor(self, x: torch.Tensor, y) -> Dict:
        y = np.asarray(y)
        out = self(x)
        target = torch.as_tensor(self.encode_targets(y), dtype=torch.long)
        proba = torch.softmax(out, dim=1).numpy()
        metrics = compute_metrics(y, self._labels(out),
                                  proba[:, self.positive_class])
        metrics["log_loss"] = float(nn.functional.cross_entropy(out, target))
        return metrics

    # ------------------------------------------------------------------ #
    # Introspection / interpretation                                      #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def explain(self, X_bin: pd.DataFrame) -> Dict[str, Optional[np.ndarray]]:
        """One forward pass returning everything needed for an explanation:
        concept activations, concept attention (attention head only), logits
        and class probabilities."""
        x = self._tensor(X_bin)
        hidden = []
        for block in self.layers:
            inp = x if not hidden else torch.cat([x] + hidden, dim=1)
            hidden.append(block(inp))
        activations = torch.cat(hidden, dim=1)
        logits = self.head(activations)
        attention = self.head.last_attention.numpy() if self.attention_head else None
        return {"activations": activations.numpy(), "attention": attention,
                "logits": logits.numpy(),
                "proba": torch.softmax(logits, dim=1).numpy()}

    def concept_activations(self, X_bin: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.explain(X_bin)["activations"])

    def contributions(self, X_bin: pd.DataFrame) -> np.ndarray:
        """Signed contribution ``w[k, c] * h'_c`` of every concept ``c`` to
        every class logit ``k`` for every object — shape ``(n, K, N)``."""
        out = self.explain(X_bin)
        h = np.asarray(out["activations"])
        if self.attention_head:
            h = h * np.asarray(out["attention"])
        return h[:, None, :] * self.class_weights()[None, :, :]

    def activated_concepts(self, attributes: Iterable[str]) -> List[ConceptSpec]:
        """Concepts fired by a set of present attributes (disjunctive
        semantics: a concept fires if *any* intent attribute is present)."""
        present = set(attributes)
        return [s for s in self.specs if s.intent & present]

    @property
    def n_concepts(self) -> int:
        return len(self.specs)

    @property
    def n_hidden_layers(self) -> int:
        return self.n_levels

    @property
    def n_connections(self) -> int:
        return sum(block[0].n_connections for block in self.layers) + self._projection().n_connections

    @property
    def n_parameters(self) -> int:
        """Effective trainable scalars: unmasked edge weights + attention logits
        (the dense weight tensors also store masked, always-zero entries)."""
        return self.n_connections + (self.n_concepts if self.attention_head else 0)

    @property
    def n_weight_entries(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def train_time_per_epoch(self) -> float:
        return self.train_time_s / self.n_epochs_run if self.n_epochs_run else 0.0

    def class_weights(self) -> np.ndarray:
        """Live concept -> class weights, shape ``(K, N)``."""
        projection = self._projection()
        return (projection.weight * projection.mask).detach().numpy()

    def concept_edges(self) -> pd.DataFrame:
        """Live concept -> concept weights of the covering relation."""
        rows = []
        for lv, block in enumerate(self.layers, start=1):
            lin = block[0]
            weights = (lin.weight * lin.mask).detach().numpy()
            for s in [x for x in self.specs if x.level == lv]:
                for sub in s.sub_concepts:
                    rows.append({"source": self.specs[sub].name, "target": s.name,
                                 "level": lv, "weight": float(weights[s.position, len(self.attributes) + sub])})
        return pd.DataFrame(rows, columns=["source", "target", "level", "weight"])

    def edge_table(self) -> pd.DataFrame:
        """Every live edge as a tidy row: ``kind`` in {attribute->concept,
        concept->concept, concept->class} plus source/target names and the
        trained weight — the single source of truth for the interpretability
        tools and the network figure."""
        rows = []
        for lv, block in enumerate(self.layers, start=1):
            lin = block[0]
            w = (lin.weight * lin.mask).detach().numpy()
            for s in [x for x in self.specs if x.level == lv]:
                for m in s.intent:
                    rows.append({"source": m, "target": s.name, "kind": "attribute->concept",
                                 "level": lv, "weight": float(w[s.position, self.attr_index[m]])})
                for sub in s.sub_concepts:
                    rows.append({"source": self.specs[sub].name, "target": s.name,
                                 "kind": "concept->concept", "level": lv,
                                 "weight": float(w[s.position, len(self.attributes) + sub])})
        class_w = self.class_weights()
        for s in self.specs:
            for k, label in enumerate(self.class_labels):
                rows.append({"source": s.name, "target": str(label), "kind": "concept->class",
                             "level": self.n_levels + 1, "weight": float(class_w[k, s.flat_index])})
        return pd.DataFrame(rows, columns=["source", "target", "kind", "level", "weight"])

    def sub_poset(self) -> List[Tuple[int, int]]:
        """Covering pairs ``(sub_flat, super_flat)`` among the selected concepts."""
        return [(sub, s.flat_index) for s in self.specs for sub in s.sub_concepts]

    def architecture(self) -> Dict[str, object]:
        return {
            "n_inputs": len(self.attributes),
            "n_hidden_layers": self.n_levels,
            "neurons_per_layer": list(self.level_sizes),
            "n_outputs": self.n_classes,
            "n_concepts": self.n_concepts,
            "n_connections": self.n_connections,
            "n_parameters": self.n_parameters,
            "n_weight_entries": self.n_weight_entries,
            "nonlinearity": self.nonlinearity_name,
            "init_scheme": self.init_scheme,
            "attention_head": self.attention_head,
        }

    def to_frame(self, lattice: DisjunctiveLattice, X_bin: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """The concept neurons with intents, extents, purities and trained weights."""
        rows = lattice.to_frame([s.concept_index for s in self.specs])
        rows = rows.set_index("index")
        weights = self.class_weights()
        prior = (torch.softmax(self.head.attention_logit.detach(), dim=0).numpy()
                 if self.attention_head else np.ones(self.n_concepts))
        importance = (np.abs(self.contributions(X_bin)).mean(axis=0) if X_bin is not None else None)
        out = []
        for s in self.specs:
            row = rows.loc[s.concept_index].to_dict()
            record = {"concept": s.name, "flat_index": s.flat_index, "level": s.level,
                      "intent": s.intent_text, "new_attributes": s.label,
                      "extent_size": s.extent_size, "attention_prior": float(prior[s.flat_index])}
            for key in ("intent_size", "stability"):
                record[key] = row[key]
            for k, label in enumerate(self.class_labels):
                record[f"purity_{label}"] = float(row.get(f"purity_{str(self.class_values[k])}", np.nan))
                record[f"f1_{label}"] = float(row.get(f"f1_{str(self.class_values[k])}", np.nan))
                record[f"weight_to_{label}"] = float(weights[k, s.flat_index])
                if importance is not None:
                    record[f"importance_{label}"] = float(importance[k, s.flat_index])
            out.append(record)
        return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Builder used by the notebooks / experiments                                  #
# --------------------------------------------------------------------------- #
def build_network(
    lattice: DisjunctiveLattice,
    selected: Sequence[int],
    y_train=None,
    nonlinearity: str = "sigmoid",
    init_scheme: str = "condprob",
    attention_head: bool = False,
    attributes: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> ConceptNetwork:
    """Create a :class:`ConceptNetwork` from a lattice and selected concepts.

    ``y_train`` is accepted for convenience (class labels are taken from the
    lattice, which was built on the same labels)."""
    return ConceptNetwork(lattice, selected, class_labels=None, nonlinearity=nonlinearity,
                          init_scheme=init_scheme, attention_head=attention_head,
                          attributes=attributes, seed=seed)
