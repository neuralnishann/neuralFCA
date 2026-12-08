"""
Standard ML baselines, evaluated on the SAME splits / metric as Neural FCA
(README 'Baseline Models': fair comparison, explicit preprocessing note).

Baselines: kNN, Naive Bayes, Logistic Regression, SVM, Decision Tree,
Random Forest, XGBoost. Numeric features are median-imputed and standardized
where needed; categorical features are one-hot encoded from training levels.
This preprocessing difference vs Neural FCA (binarized attributes) is stated
in the report.

The Decision Tree and Logistic Regression are also exported in interpretable
form (rules / coefficients) for the interpretability comparison — see
``interpret.py``.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from importlib.util import find_spec as _find_spec
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import make_tabular_views
from .evaluation import compute_metrics

# XGBoost must be imported *before* torch: importing it after torch makes
# ``fit`` segfault the interpreter (observed with torch 2.15 / xgboost 3.4 on
# macOS arm64, Python 3.14).  Import this module before any torch-pulling
# module and XGBoost runs in-process; if torch got there first, the shim below
# fits/predicts XGBoost in a short-lived subprocess whose import order is
# guaranteed.
_XGB_INPROCESS = "torch" not in sys.modules
XGBClassifier = None
if _XGB_INPROCESS:
    try:
        from xgboost import XGBClassifier
    except Exception:  # pragma: no cover - xgboost missing
        XGBClassifier = None
_XGB_INSTALLED = XGBClassifier is not None or _find_spec("xgboost") is not None

_XGB_SUBPROCESS_SCRIPT = """
import pickle, sys
import xgboost                      # first import of this process: before any torch
from xgboost import XGBClassifier

payload = pickle.loads(sys.stdin.buffer.read())
clf = XGBClassifier(**payload["params"])
clf.fit(payload["X_train"], payload["y_train"])
y_pred = clf.predict(payload["X_test"]).astype(int)
y_prob = clf.predict_proba(payload["X_test"])[:, 1]
sys.stdout.buffer.write(pickle.dumps({"y_pred": y_pred, "y_prob": y_prob}))
"""


class _XGBClassifierShim:
    """XGBoost with the import-order workaround.

    Fits and predicts in-process when xgboost could be imported before torch,
    otherwise in an isolated interpreter (``sys.executable``), returning the
    same predict / predict_proba interface as the sklearn estimators.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.params = dict(n_estimators=300, max_depth=4, learning_rate=0.1,
                           eval_metric="logloss", random_state=random_state, verbosity=0)
        self._train: Tuple[np.ndarray, np.ndarray] | None = None
        self.model_ = None

    def fit(self, X, y) -> "_XGBClassifierShim":
        self._train = (np.asarray(X, dtype=float), np.asarray(y))
        if XGBClassifier is not None:
            self.model_ = XGBClassifier(**self.params).fit(*self._train)
        return self

    def _predict_remote(self, X) -> Tuple[np.ndarray, np.ndarray]:
        payload = pickle.dumps({"params": self.params,
                                "X_train": self._train[0], "y_train": self._train[1],
                                "X_test": np.asarray(X, dtype=float)})
        proc = subprocess.run([sys.executable, "-c", _XGB_SUBPROCESS_SCRIPT],
                              input=payload, capture_output=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError("XGBoost subprocess failed:\n" + proc.stderr.decode()[-800:])
        out = pickle.loads(proc.stdout)
        return out["y_pred"].astype(int), out["y_prob"]

    def predict(self, X) -> np.ndarray:
        if XGBClassifier is not None:
            return self.model_.predict(np.asarray(X, dtype=float))
        return self._predict_remote(X)[0]

    def predict_proba(self, X) -> np.ndarray:
        if XGBClassifier is not None:
            return self.model_.predict_proba(np.asarray(X, dtype=float))
        _, y_prob = self._predict_remote(X)
        return np.stack([1.0 - y_prob, y_prob], axis=1)


def build_baselines(random_state: int = 42) -> Dict[str, object]:
    """The 7 baselines with their preprocessing (imputation [+ scaling]).

    XGBoost is wrapped in :class:`_XGBClassifierShim` (import-order safety)."""
    models: Dict[str, object] = {
        "kNN": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "NaiveBayes": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", GaussianNB()),
        ]),
        "LogReg": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=random_state)),
        ]),
        "SVM": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", SVC(probability=True, random_state=random_state)),
        ]),
        "DecisionTree": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=random_state)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=random_state)),
        ]),
    }
    if _XGB_INSTALLED:
        models["XGBoost"] = _XGBClassifierShim(random_state=random_state)
    return models


def run_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    return_models: bool = False,
    categorical_columns: Optional[Sequence[str]] = None,
):
    """Fit + evaluate every baseline on the given split.

    Categorical features are one-hot encoded using levels from the training
    split. If not supplied, non-numeric columns are treated as categorical;
    numeric categorical codes should be named explicitly by the caller.

    Returns ``{'table': DataFrame, 'models': Dict[str, Pipeline]}``.
    """
    if categorical_columns is None:
        categorical_columns = [
            c for c in X_train.columns
            if not pd.api.types.is_numeric_dtype(X_train[c])
        ]
    X_train_model, X_test_model = make_tabular_views(
        X_train, X_test, list(categorical_columns),
    )
    rows: List[Dict] = []
    models = build_baselines(random_state)
    for name, pipe in models.items():
        pipe.fit(X_train_model, y_train)
        y_pred = pipe.predict(X_test_model)
        y_prob = None
        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test_model)[:, 1]
        m = compute_metrics(y_test, y_pred, y_prob)
        rows.append({"model": name, **m})
    table = pd.DataFrame(rows)
    return ({"table": table, "models": models} if return_models else {"table": table})
