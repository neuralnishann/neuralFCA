"""
Binarization (scaling) strategies: raw features -> binary attributes ``M``.

README requirements:
    * numerical features -> interval bins (fixed-width, equal-frequency /
      percentile, entropy-based) or threshold attributes ``x <= t`` / ``x > t``;
    * categorical features -> one-hot encoding (rare categories merged);
    * binary features -> used unchanged;
    * the report must justify bins / thresholds / rare categories / missing
      values and state the final number of binary attributes ``|M|``;
    * too coarse binning loses information, too fine binning blows up the
      lattice.

Design
------
Every strategy is a :class:`Binarizer` that **routes each column by its type**
(numeric / categorical / binary) and is **fitted on the training split only**
— cut points, tree splits and category lists are learned there and reused on
the test split, so strategies can be swapped without leakage.  Everything that
was learned is stored in a :class:`BinarizationSpec` (the justification of the
thresholds asked by the report).

Attribute names are human-readable (``"Glucose in (105.7, 129]"``,
``"Age > 60"``, ``"Sex=female"``) because they become the *intents* of the
concept neurons and must be readable in the interpretability analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


# --------------------------------------------------------------------------- #
# What was learned                                                             #
# --------------------------------------------------------------------------- #
@dataclass
class BinarizationSpec:
    """Record of everything learned during ``fit``."""

    strategy: str
    n_bins: Optional[int] = None
    min_category_freq: float = 0.05
    kinds: Dict[str, str] = field(default_factory=dict)      # feature -> numeric/categorical/binary
    cuts: Dict[str, List[float]] = field(default_factory=dict)
    levels: Dict[str, List[str]] = field(default_factory=dict)
    n_missing: Dict[str, int] = field(default_factory=dict)
    dropped: List[str] = field(default_factory=list)
    n_attributes: int = 0

    def to_frame(self, attributes_per_feature: Optional[Dict[str, int]] = None) -> pd.DataFrame:
        """Per-feature binning strategy (the table the README asks for)."""
        rows = []
        for feat, kind in self.kinds.items():
            if kind == "numeric" and self.strategy == "domain":
                how = f"threshold attributes x <= t / x > t at {self.cuts.get(feat, [])}"
            elif kind == "numeric":
                how = f"{len(self.cuts.get(feat, [])) + 1} interval bins, cuts at {self.cuts.get(feat, [])}"
            elif kind == "categorical":
                how = f"one-hot over {self.levels.get(feat, [])} (rarer categories -> other)"
            else:
                how = "binary, used unchanged"
            rows.append({
                "feature": feat, "type": kind,
                "strategy": self.strategy if kind == "numeric" else ("one-hot" if kind == "categorical" else "unchanged"),
                "n_attributes": (attributes_per_feature or {}).get(feat, np.nan),
                "n_missing_train": self.n_missing.get(feat, 0),
                "rare_category_threshold": (self.min_category_freq
                                             if kind == "categorical" else np.nan),
                "missing_policy": (
                    "numeric median" if kind == "numeric" else
                    ("category if frequent enough, otherwise other"
                     if kind == "categorical" else "binary zero")
                ),
                "parameters": how,
            })
        return pd.DataFrame(rows)

    def describe(self) -> str:
        text = [f"strategy={self.strategy}, n_bins={self.n_bins}, |M|={self.n_attributes}"]
        for feat, kind in self.kinds.items():
            if kind == "numeric":
                text.append(f"  {feat}: cuts at {self.cuts.get(feat, [])}")
            elif kind == "categorical":
                text.append(f"  {feat}: one-hot {self.levels.get(feat, [])}")
            else:
                text.append(f"  {feat}: binary, unchanged")
        if self.dropped:
            text.append(f"  dropped constant attributes: {self.dropped}")
        return "\n".join(text)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def round_cut(value: float) -> float:
    """Cut points are rounded to 4 significant digits *before* binning, so the
    printed threshold is exactly the threshold that is applied."""
    return float(f"{float(value):.4g}")


def _clean_edges(raw: Sequence[float], lo: float, hi: float) -> List[float]:
    edges = sorted({round_cut(v) for v in raw})
    return [e for e in edges if lo < e < hi]


def _interval_frame(values: np.ndarray, edges: Sequence[float], col: str) -> pd.DataFrame:
    """Disjoint one-hot interval attributes from increasing cut points."""
    if len(edges) == 0:                       # constant feature / no usable cut
        return pd.DataFrame({f"{col} (any)": np.ones(len(values), dtype=bool)})
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    labels, lo = [], None
    for hi in edges:
        labels.append(f"{col} <= {hi:g}" if lo is None else f"{col} in ({lo:g}, {hi:g}]")
        lo = hi
    labels.append(f"{col} > {edges[-1]:g}")
    idx = np.clip(idx, 0, len(labels) - 1)
    onehot = np.zeros((len(values), len(labels)), dtype=bool)
    onehot[np.arange(len(values)), idx] = True
    return pd.DataFrame(onehot, columns=labels)


def _threshold_frame(values: np.ndarray, cuts: Sequence[float], col: str) -> pd.DataFrame:
    """Threshold attributes ``x <= t`` / ``x > t`` for every cut point."""
    data = {}
    for t in cuts:
        data[f"{col} <= {t:g}"] = values <= t
        data[f"{col} > {t:g}"] = values > t
    if not data:
        data[f"{col} (any)"] = np.ones(len(values), dtype=bool)
    return pd.DataFrame(data)


# --------------------------------------------------------------------------- #
# Base class: fit/transform with column-type routing                           #
# --------------------------------------------------------------------------- #
class Binarizer:
    """Fit-on-train / transform-everywhere binarization with type routing."""

    strategy_name = "base"

    def __init__(self, n_bins: int = 3, cat_cols: Optional[Sequence[str]] = None,
                 binary_cols: Optional[Sequence[str]] = None,
                 min_category_freq: float = 0.05, random_state: int = 42):
        if int(n_bins) < 2:
            raise ValueError("n_bins must be >= 2")
        self.cat_cols = list(cat_cols or [])
        self.binary_cols = list(binary_cols or [])
        self.random_state = random_state
        self.spec = BinarizationSpec(strategy=self.strategy_name, n_bins=int(n_bins),
                                     min_category_freq=min_category_freq)
        self.columns_: List[str] = []
        self.columns_out_: List[str] = []
        self.kinds_: Dict[str, str] = {}
        self.medians_: Dict[str, float] = {}
        self.levels_: Dict[str, List[str]] = {}
        self.cuts_: Dict[str, List[float]] = {}
        self.constant_: List[str] = []

    @property
    def n_bins(self) -> int:
        return int(self.spec.n_bins)

    # -- public API ------------------------------------------------------------ #
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "Binarizer":
        self.columns_ = list(X.columns)
        self.kinds_, self.medians_, self.levels_, self.cuts_ = {}, {}, {}, {}
        for col in self.columns_:
            s = X[col]
            kind = self._column_kind(col, s)
            self.kinds_[col] = kind
            self.spec.kinds[col] = kind
            self.spec.n_missing[col] = int(s.isna().sum())
            if kind == "numeric":
                self.medians_[col] = float(s.median()) if s.notna().any() else 0.0
                self._fit_numeric(col, s.fillna(self.medians_[col]), y)
                self.spec.cuts[col] = list(self.cuts_[col])
            elif kind == "categorical":
                self.levels_[col] = self._frequent_levels(s)
                self.spec.levels[col] = list(self.levels_[col])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.columns_:
            raise RuntimeError("call fit() first")
        blocks = [self._transform_column(col, X[col]) for col in self.columns_]
        out = pd.concat(blocks, axis=1).astype(bool)
        out = out.drop(columns=[c for c in self.constant_ if c in out.columns])
        self.columns_out_ = list(out.columns)
        self.spec.n_attributes = int(out.shape[1])
        self.attributes_per_feature_ = {
            feat: sum(1 for c in out.columns if c.startswith(f"{feat} ") or c.startswith(f"{feat}="))
            for feat in self.columns_
        }
        return out

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.constant_ = []
        out = self.fit(X, y).transform(X)
        constant = [c for c in out.columns if out[c].all() or not out[c].any()]
        if constant:                      # empty / saturated attributes are useless
            out = out.drop(columns=constant)
            self.constant_ = list(constant)
            self.spec.dropped = list(constant)
        self.columns_out_ = list(out.columns)
        self.spec.n_attributes = int(out.shape[1])
        return out

    # -- column routing -------------------------------------------------------- #
    def _column_kind(self, col: str, s: pd.Series) -> str:
        if col in self.binary_cols:
            return "binary"
        if col in self.cat_cols:
            return "categorical"
        if s.dtype == bool:
            return "binary"
        if not pd.api.types.is_numeric_dtype(s):
            return "categorical"
        values = set(pd.unique(s.dropna()))
        return "binary" if values <= {0, 1} else "numeric"

    def _frequent_levels(self, s: pd.Series) -> List[str]:
        """Categories seen in at least ``min_category_freq`` of the train rows
        (rarer ones are merged into ``other``); at least one level is kept."""
        freq = s.fillna("missing").astype(str).value_counts(normalize=True)
        keep = [lvl for lvl, f in freq.items() if f >= self.spec.min_category_freq]
        if not keep:
            keep = [freq.index[0]]
        return sorted(keep)

    def _transform_column(self, col: str, s: pd.Series) -> pd.DataFrame:
        kind = self.kinds_[col]
        if kind == "numeric":
            return self._transform_numeric(col, s.fillna(self.medians_[col]).to_numpy(dtype=float))
        if kind == "binary":
            return pd.DataFrame({f"{col}=1": (s.fillna(0) == 1).to_numpy(dtype=bool)}, index=s.index)
        values = s.fillna("missing").astype(str)
        data = {f"{col}={lvl}": (values == lvl).to_numpy(dtype=bool) for lvl in self.levels_[col]}
        covered = np.logical_or.reduce(list(data.values())) if data else np.zeros(len(values), bool)
        data[f"{col}=other"] = ~covered
        return pd.DataFrame(data, index=s.index)

    # -- numeric hooks (implemented by the strategies) -------------------------- #
    def _fit_numeric(self, col: str, s: pd.Series, y: Optional[pd.Series]) -> None:
        raise NotImplementedError

    def _transform_numeric(self, col: str, values: np.ndarray) -> pd.DataFrame:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Strategy 1: fixed-width (equal-width) bins                                   #
# --------------------------------------------------------------------------- #
class FixedWidthBinarizer(Binarizer):
    strategy_name = "fixed_width"

    def _fit_numeric(self, col, s, y):
        lo, hi = float(s.min()), float(s.max())
        self.cuts_[col] = _clean_edges(np.linspace(lo, hi, self.n_bins + 1)[1:-1], lo, hi)

    def _transform_numeric(self, col, values):
        return _interval_frame(values, self.cuts_[col], col)


# --------------------------------------------------------------------------- #
# Strategy 2: percentile (equal-frequency) bins                                #
# --------------------------------------------------------------------------- #
class PercentileBinarizer(Binarizer):
    strategy_name = "percentile"

    def _fit_numeric(self, col, s, y):
        quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.cuts_[col] = _clean_edges(np.quantile(s.to_numpy(dtype=float), quantiles),
                                       float(s.min()), float(s.max()))

    def _transform_numeric(self, col, values):
        return _interval_frame(values, self.cuts_[col], col)


# --------------------------------------------------------------------------- #
# Strategy 3: entropy-based (supervised) bins                                  #
# --------------------------------------------------------------------------- #
class EntropyBinarizer(Binarizer):
    """Cut points = splits of a shallow entropy decision tree trained on the
    train split (Fayyad–Irani-style supervised discretization): the bins are
    chosen where they carry the most information about the class."""

    strategy_name = "entropy"

    def _fit_numeric(self, col, s, y):
        if y is None:
            raise ValueError("Entropy binarization needs the target y")
        tree = DecisionTreeClassifier(
            criterion="entropy", max_leaf_nodes=self.n_bins, random_state=self.random_state,
            min_samples_leaf=max(5, int(0.01 * len(s))),
        )
        tree.fit(s.to_numpy(dtype=float).reshape(-1, 1), np.asarray(y))
        cuts = [float(t) for t in tree.tree_.threshold if t > -2] or [float(s.median())]
        self.cuts_[col] = _clean_edges(cuts, float(s.min()), float(s.max())) \
            or [round_cut(float(s.median()))]

    def _transform_numeric(self, col, values):
        return _interval_frame(values, self.cuts_[col], col)


# --------------------------------------------------------------------------- #
# Strategy 4: domain (clinically justified) thresholds                         #
# --------------------------------------------------------------------------- #
class DomainThresholdBinarizer(Binarizer):
    """Threshold attributes ``x <= t`` / ``x > t`` at domain-meaningful cut
    points.  Features without a domain cut fall back to percentile bins."""

    strategy_name = "domain"

    DEFAULT_THRESHOLDS = {
        # Pima Indians Diabetes — clinical reference values
        "Pregnancies": [2, 6],
        "Glucose": [100, 126, 140],          # normal / pre-diabetes (100) / diabetes (126) / poor control
        "BloodPressure": [80, 90],           # normal / elevated / hypertension
        "SkinThickness": [25],
        "Insulin": [130, 260],               # normal / elevated / high
        "BMI": [25, 30, 35],                 # normal / overweight / obesity / class II
        "DiabetesPedigreeFunction": [0.25, 0.5],
        "Age": [30, 45, 60],
    }

    def __init__(self, thresholds: Optional[Dict[str, Sequence[float]]] = None, **kwargs):
        super().__init__(**kwargs)
        self.thresholds = dict(self.DEFAULT_THRESHOLDS)
        self.thresholds.update(thresholds or {})
        self._fallback = PercentileBinarizer(n_bins=self.n_bins, random_state=self.random_state)

    def _fit_numeric(self, col, s, y):
        lo, hi = float(s.min()), float(s.max())
        cuts = _clean_edges(self.thresholds.get(col, []), lo, hi)
        if not cuts:                          # no domain knowledge -> percentiles
            self._fallback.cuts_ = {col: []}
            self._fallback._fit_numeric(col, s, y)
            cuts = list(self._fallback.cuts_[col])
        self.cuts_[col] = cuts

    def _transform_numeric(self, col, values):
        return _threshold_frame(values, self.cuts_[col], col)


# --------------------------------------------------------------------------- #
# Factory                                                                      #
# --------------------------------------------------------------------------- #
def make_binarizer(strategy: str, n_bins: int = 3, thresholds=None,
                   random_state: int = 42, cat_cols: Optional[Sequence[str]] = None,
                   binary_cols: Optional[Sequence[str]] = None,
                   min_category_freq: float = 0.05) -> Binarizer:
    """Factory used by the notebooks / experiments.

    ``strategy`` in {"fixed", "percentile", "entropy", "domain"}.
    """
    common = dict(cat_cols=cat_cols, binary_cols=binary_cols,
                  min_category_freq=min_category_freq, random_state=random_state)
    key = strategy.lower()
    if key in ("fixed", "fixed_width", "uniform"):
        return FixedWidthBinarizer(n_bins=n_bins, **common)
    if key in ("percentile", "quantile"):
        return PercentileBinarizer(n_bins=n_bins, **common)
    if key in ("entropy", "supervised"):
        return EntropyBinarizer(n_bins=n_bins, **common)
    if key in ("domain", "threshold"):
        return DomainThresholdBinarizer(thresholds=thresholds, n_bins=n_bins, **common)
    raise ValueError(f"Unknown binarization strategy '{strategy}'")


BINARIZATION_GRID = [
    ("percentile", 2), ("percentile", 3), ("percentile", 4),
    ("fixed", 2), ("fixed", 3), ("fixed", 4),
    ("entropy", 2), ("entropy", 3), ("entropy", 4),
    ("domain", 0),
]


# --------------------------------------------------------------------------- #
# EDA helper: how informative is every binary attribute?                       #
# --------------------------------------------------------------------------- #
def attribute_target_table(X_bin: pd.DataFrame, y, positive_label=None) -> pd.DataFrame:
    """Prevalence, class purity, recall and target correlation of every binary
    attribute — the 'correlation with target' justification of the cuts."""
    y = np.asarray(y)
    labels = np.unique(y)
    pos = labels[-1] if positive_label is None else positive_label
    positive = (y == pos).astype(float)
    n_pos = positive.sum()
    rows = []
    for col in X_bin.columns:
        x = X_bin[col].to_numpy(dtype=float)
        n_attr = x.sum()
        tp = float((x * positive).sum())
        purity = tp / n_attr if n_attr else 0.0
        recall = tp / n_pos if n_pos else 0.0
        corr = (float(np.corrcoef(x, positive)[0, 1])
                if (x.std() > 0 and positive.std() > 0) else 0.0)
        rows.append({
            "attribute": col, "prevalence": float(x.mean()),
            "purity": purity, "recall": recall,
            "f1": 2 * purity * recall / (purity + recall) if (purity + recall) else 0.0,
            "f1_any": max(2 * purity * recall / (purity + recall) if (purity + recall) else 0.0,
                          2 * (1 - purity) * (1 - recall) / ((1 - purity) + (1 - recall))
                          if ((1 - purity) + (1 - recall)) else 0.0),
            "correlation": corr,
        })
    return pd.DataFrame(rows).sort_values("correlation", key=np.abs, ascending=False).reset_index(drop=True)
