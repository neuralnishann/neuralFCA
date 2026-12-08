"""
Data loading, splitting and EDA summaries.

Three open classification datasets are used (README 'Excellent solution':
*test the approach on two or more datasets*; minimum pipeline: *hundreds of
rows, varied feature types*):

1. **Pima Indians Diabetes** (primary) — ``data/raw/pima_diabetes.csv``:
   768 patients, 8 numeric features, target ``Outcome`` (1 = diabetic).
   A zero in Glucose / BloodPressure / SkinThickness / Insulin / BMI is
   physiologically impossible and encodes a *missing* measurement: these
   zeros are exposed as NaN and imputed with the train-split median.
2. **Breast Cancer Wisconsin (Diagnostic)** — 569 samples, 30 numeric
   features, target ``diagnosis`` (1 = malignant); bundled with scikit-learn
   and cached as ``data/raw/breast_cancer.csv``.
3. **Titanic** (Kaggle training set) — 891 passengers with *mixed-type*
   features: numeric (Age, Fare, counts), categorical (Sex, Embarked,
   Pclass) and missing values; target ``Survived``.  Stored as
   ``data/raw/titanic.csv`` (downloaded once on first use).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer as _sklearn_breast_cancer
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# Loaders                                                                      #
# --------------------------------------------------------------------------- #
PIMA_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
PIMA_TARGET = "Outcome"
PIMA_URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/"
            "master/pima-indians-diabetes.data.csv")
PIMA_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

BC_TARGET = "diagnosis"

TITANIC_TARGET = "Survived"
TITANIC_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TITANIC_CATEGORICAL = ["Pclass", "Sex", "Embarked"]
TITANIC_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def load_pima(data_dir: str | Path = "data/raw", force_download: bool = False) -> pd.DataFrame:
    """Pima Indians Diabetes (768 x 9); downloads the canonical CSV once."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "pima_diabetes.csv"
    if path.exists() and not force_download:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(PIMA_URL, header=None)
        df.columns = PIMA_FEATURES + [PIMA_TARGET]
        df.to_csv(path, index=False)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[PIMA_FEATURES + [PIMA_TARGET]].copy()
    df[PIMA_TARGET] = df[PIMA_TARGET].astype(int)
    return df


def load_breast_cancer(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Breast Cancer Wisconsin (Diagnostic), cached as CSV (569 x 31).

    The target is recoded so that 1 = malignant (the positive class)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "breast_cancer.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0)
    else:
        raw = _sklearn_breast_cancer()
        df = pd.DataFrame(raw.data, columns=list(raw.feature_names))
        df[BC_TARGET] = raw.target            # sklearn: 0 = malignant, 1 = benign
        df.to_csv(path)
    df = df.rename(columns={c: str(c).strip() for c in df.columns})
    df[BC_TARGET] = (1 - df[BC_TARGET]).astype(int)
    return df


_TITANIC_ALIASES = {"passengerid": "PassengerId", "survived": "Survived", "pclass": "Pclass",
                    "name": "Name", "sex": "Sex", "age": "Age", "sibsp": "SibSp",
                    "parch": "Parch", "ticket": "Ticket", "fare": "Fare",
                    "cabin": "Cabin", "embarked": "Embarked"}


def _normalize_titanic(raw: pd.DataFrame) -> pd.DataFrame:
    """Accept the Kaggle schema under either naming convention (Kaggle / OpenML)."""
    out = raw.copy()
    out.columns = [_TITANIC_ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in out.columns]
    return out


def load_titanic(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Titanic (Kaggle training set): 891 passengers, mixed-type features.

    Identifiers (PassengerId, Name, Ticket) and Cabin (77% missing) are
    dropped; everything else is kept.  The cleaned frame is cached as
    ``titanic.csv`` next to the other datasets (downloaded once on first use
    from the public Kaggle mirror, with OpenML as a fallback)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "titanic.csv"
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = None
        errors = []
        for source in ("kaggle", "openml"):
            try:
                if source == "kaggle":
                    df = pd.read_csv(TITANIC_URL)
                else:  # pragma: no cover - only used when the mirror is unreachable
                    from sklearn.datasets import fetch_openml
                    frame = fetch_openml("titanic", version=1, as_frame=True).frame
                    df = _normalize_titanic(frame)
                break
            except Exception as exc:  # pragma: no cover - network fallback
                errors.append(f"{source}: {exc}")
                df = None
        if df is None:
            raise RuntimeError(
                "Could not download the Titanic dataset (" + "; ".join(errors) +
                f"). Please place Kaggle's `train.csv` (or `titanic.csv`) in `{data_dir}`."
            )
        df = _normalize_titanic(df)
        df = df[TITANIC_FEATURES + [TITANIC_TARGET]]
        df.to_csv(path, index=False)
    missing = [c for c in TITANIC_FEATURES + [TITANIC_TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"titanic.csv is missing columns {missing}")
    df = df[TITANIC_FEATURES + [TITANIC_TARGET]].copy()
    df[TITANIC_TARGET] = df[TITANIC_TARGET].astype(int)
    df["Pclass"] = df["Pclass"].astype(int)
    return df


# --------------------------------------------------------------------------- #
# Dataset registry                                                             #
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    """A dataset bundle: raw frame + metadata used across the pipeline."""

    name: str
    display_name: str
    df: pd.DataFrame
    target: str
    positive_label: int
    negative_label: int
    positive_name: str
    negative_name: str
    zero_as_missing: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    # per-dataset defaults of the Neural FCA configuration
    binarization: str = "percentile"
    n_bins: int = 3
    max_intent_size: int = 3
    reference: str = ""

    @property
    def feature_columns(self) -> List[str]:
        return [c for c in self.df.columns if c != self.target]

    @property
    def numeric_columns(self) -> List[str]:
        return [c for c in self.feature_columns if c not in self.categorical_columns]


DATASET_META: Dict[str, dict] = {
    "pima": dict(
        display_name="Pima Indians Diabetes", target=PIMA_TARGET,
        positive_label=1, negative_label=0, positive_name="diabetic", negative_name="healthy",
        zero_as_missing=list(PIMA_ZERO_AS_MISSING), categorical_columns=[],
        binarization="percentile", n_bins=3, max_intent_size=3,
        reference="UCI Machine Learning Repository / Kaggle: 768 patients, 8 numeric features",
    ),
    "breast_cancer": dict(
        display_name="Breast Cancer Wisconsin (Diagnostic)", target=BC_TARGET,
        positive_label=1, negative_label=0, positive_name="malignant", negative_name="benign",
        zero_as_missing=[], categorical_columns=[],
        binarization="percentile", n_bins=2, max_intent_size=3,
        reference="scikit-learn ``load_breast_cancer``: 569 samples, 30 numeric features",
    ),
    "titanic": dict(
        display_name="Titanic (Kaggle training set)", target=TITANIC_TARGET,
        positive_label=1, negative_label=0, positive_name="survived", negative_name="died",
        zero_as_missing=[], categorical_columns=list(TITANIC_CATEGORICAL),
        binarization="percentile", n_bins=3, max_intent_size=3,
        reference="Kaggle Titanic: 891 passengers, numeric + categorical features, missing values",
    ),
}

_ALIASES = {"pima": "pima", "diabetes": "pima", "breast_cancer": "breast_cancer",
            "cancer": "breast_cancer", "wdbc": "breast_cancer", "titanic": "titanic"}
_LOADERS = {"pima": load_pima, "breast_cancer": load_breast_cancer, "titanic": load_titanic}


def get_dataset(name: str, data_dir: str | Path = "data/raw") -> Dataset:
    """Load one of the supported datasets with its metadata."""
    key = _ALIASES.get(str(name).strip().lower())
    if key is None:
        raise ValueError(f"Unknown dataset '{name}' (use one of {sorted(_ALIASES)})")
    meta = DATASET_META[key]
    return Dataset(name=key, df=_LOADERS[key](data_dir), **meta)


# --------------------------------------------------------------------------- #
# Missing values                                                               #
# --------------------------------------------------------------------------- #
def mark_zero_as_missing(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Replace impossible zeros by NaN (see module docstring)."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].replace(0, np.nan)
    return out


class MedianImputer:
    """Leakage-free median imputation: medians are *fitted on the train split*
    only for numeric columns. Categorical columns are left unchanged so their
    missing values can be represented as a category by the encoders."""

    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns
        self.medians_: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "MedianImputer":
        """Learn medians for numeric columns only, unless columns are specified."""
        cols = self.columns if self.columns is not None else list(
            df.select_dtypes(include=[np.number]).columns
        )
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f"Imputation columns not found: {sorted(missing)}")
        non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            raise TypeError(f"Median imputation requires numeric columns: {non_numeric}")
        self.medians_ = {c: float(df[c].median()) for c in cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, m in self.medians_.items():
            out[c] = out[c].fillna(m)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# --------------------------------------------------------------------------- #
# Splitting                                                                    #
# --------------------------------------------------------------------------- #
def stratified_split(df: pd.DataFrame, target: str, test_size: float = 0.25,
                     random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split with a fixed ``random_state`` (README)."""
    train, test = train_test_split(df, test_size=test_size, stratify=df[target],
                                   random_state=random_state)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def validation_indices(y: pd.Series, fraction: float = 0.2,
                       random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified inner split of the train labels into (fit, validation) rows —
    used to choose N / monitor validation curves without touching the test set."""
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    if fraction <= 0 or fraction >= 1:
        return np.arange(len(y)), np.zeros(0, dtype=int)
    fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=fraction,
                                        stratify=y, random_state=random_state)
    return np.sort(fit_idx), np.sort(val_idx)


def make_tabular_views(X_train: pd.DataFrame, X_test: pd.DataFrame,
                       categorical_columns: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Model-ready numeric views for the standard baselines: numeric features
    as they are, categorical features one-hot encoded with the *train* levels
    (missing values become a ``missing`` level)."""
    cat = [c for c in categorical_columns if c in X_train.columns]

    def encode(X: pd.DataFrame) -> pd.DataFrame:
        parts = [X.drop(columns=cat).astype(float).reset_index(drop=True)]
        for c in cat:
            values = X[c].fillna("missing").astype(str)
            for lvl in levels[c]:
                parts.append(pd.DataFrame({f"{c}={lvl}": (values == lvl).to_numpy(dtype=float)}))
        return pd.concat(parts, axis=1)

    levels = {c: sorted(X_train[c].fillna("missing").astype(str).unique()) for c in cat}
    return encode(X_train), encode(X_test)


# --------------------------------------------------------------------------- #
# EDA                                                                          #
# --------------------------------------------------------------------------- #
def eda_summary(df: pd.DataFrame, target: str, positive_label: int = 1) -> Dict:
    """Statistics used by notebook 01 and the report."""
    counts = df[target].value_counts()
    desc = df.describe().T
    return {
        "shape": tuple(int(v) for v in df.shape),
        "n_features": int(df.shape[1] - 1),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "positive_share": float((df[target] == positive_label).mean()),
        "missing_per_column": {str(k): int(v) for k, v in df.isna().sum().items()},
        "n_missing_total": int(df.isna().sum().sum()),
        "describe": desc,
    }
