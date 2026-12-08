"""
High-level training / evaluation orchestration + experiment sweeps.

``run_pipeline`` executes the full Neural FCA pipeline for one configuration:

    load -> split -> impute -> binarize -> context -> monotone lattice
         -> (stability) -> greedy top-N selection -> concept network
         -> fit -> evaluate

``sweep_*`` functions implement the Good/Excellent-solution comparisons
(binarization strategies, selection metrics, activations, initializations,
concept-budget N, multi-split stability, gating ablation, second dataset).
Every sweep returns a tidy DataFrame so results can be saved to CSV and
plotted directly.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import viz
from .baselines import run_baselines
from .concept_selection import (annotate_stability, coverage_report, interpretability_proxies,
                                select_top_concepts)
from .context import compute_disjunctive_lattice
from .data import (Dataset, MedianImputer, eda_summary, get_dataset, mark_zero_as_missing,
                   stratified_split, validation_indices)
from .evaluation import compute_metrics
from .network_builder import build_network
from .scaling import make_binarizer


# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
@dataclass
class NFCAConfig:
    """One Neural FCA configuration (everything the report must fix)."""

    # data / binarization
    dataset: str = "pima"
    binarization: str = "percentile"
    n_bins: int = 3
    # lattice
    lattice_algo: str = "direct"                # exact k-level enumeration
    max_intent_size: Optional[int] = 3          # k of the k-level diagram
    min_extent_size: int = 5
    # selection
    selection_metric: str = "f1"
    alpha: float = 0.5
    top_n: int = 30
    min_purity: float = 0.0
    min_support: float = 0.0
    use_stability: bool = False
    # network
    nonlinearity: str = "sigmoid"
    init_scheme: str = "condprob"
    gated_head: bool = True
    class_weight: Optional[str] = None         # None | "balanced" (inverse-frequency CE weights)
    tune_threshold: bool = True                # adopted default: the positive-probability
                                               # threshold is tuned on a held-out validation
                                               # split (validation F1 0.729 -> test F1 0.685,
                                               # beats every baseline on the fixed split)
    selection_strategy: str = "topn"           # "topn" | "diverse"
    # training
    n_epochs: int = 3000
    lr: float = 1e-2
    weight_decay: float = 0.0
    # protocol
    random_state: int = 42
    test_size: float = 0.25

    @property
    def tag(self) -> str:
        """Short string identifying the configuration in tables/plots."""
        return (f"{self.dataset}|{self.binarization}|{self.selection_metric}"
                f"|{self.nonlinearity}|{self.init_scheme}|N={self.top_n}"
                f"|{'gated' if self.gated_head else 'plain'}|rs={self.random_state}")


# --------------------------------------------------------------------------- #
# Data preparation shared by NFCA and baselines                                #
# --------------------------------------------------------------------------- #
@dataclass
class PreparedData:
    """A prepared split: imputed raw frames + binarized frames + metadata."""

    ds: Dataset
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_bin: pd.DataFrame
    X_test_bin: pd.DataFrame
    binarizer_spec: str
    n_attributes: int
    X_val: Optional[pd.DataFrame] = None
    y_val: Optional[pd.Series] = None
    X_val_bin: Optional[pd.DataFrame] = None
    X_calibration: Optional[pd.DataFrame] = None
    y_calibration: Optional[pd.Series] = None
    X_calibration_bin: Optional[pd.DataFrame] = None
    binarizer: Optional[object] = None       # fitted Binarizer (spec + cut points)


def prepare_data(
    cfg: NFCAConfig,
    data_dir: str = "data/raw",
    validation_fraction: Optional[float] = None,
    calibration_fraction: Optional[float] = None,
    validation_random_state: Optional[int] = None,
) -> PreparedData:
    """Split -> fit preprocessing on the fit rows -> transform held-out rows.

    With ``validation_fraction``, the returned train rows are separated from
    validation before imputation, binarization, lattice construction, or
    concept selection. ``calibration_fraction`` reserves a further subset of
    those fit rows for threshold calibration, leaving validation independent
    for model selection.
    """
    if calibration_fraction is not None and validation_fraction is None:
        raise ValueError("calibration_fraction requires validation_fraction")
    for name, fraction in (("validation_fraction", validation_fraction),
                           ("calibration_fraction", calibration_fraction)):
        if fraction is not None and not 0 < fraction < 1:
            raise ValueError(f"{name} must be between 0 and 1")

    ds = get_dataset(cfg.dataset, data_dir)
    df = mark_zero_as_missing(ds.df, ds.zero_as_missing)
    train_df, test_df = stratified_split(df, ds.target,
                                         test_size=cfg.test_size,
                                         random_state=cfg.random_state)

    val_df = calibration_df = None
    if validation_fraction is not None:
        validation_seed = (cfg.random_state if validation_random_state is None
                           else int(validation_random_state))
        fitval_idx, val_idx = validation_indices(
            train_df[ds.target], fraction=validation_fraction,
            random_state=validation_seed,
        )
        fitval_df = train_df.iloc[fitval_idx].reset_index(drop=True)
        val_df = train_df.iloc[val_idx].reset_index(drop=True)
        if calibration_fraction is not None:
            fit_idx, calibration_idx = validation_indices(
                fitval_df[ds.target], fraction=calibration_fraction,
                random_state=validation_seed + 1,
            )
            calibration_df = fitval_df.iloc[calibration_idx].reset_index(drop=True)
            train_df = fitval_df.iloc[fit_idx].reset_index(drop=True)
        else:
            train_df = fitval_df

    y_train = train_df[ds.target].reset_index(drop=True)
    y_test = test_df[ds.target].reset_index(drop=True)
    X_train = train_df[ds.feature_columns].reset_index(drop=True)
    X_test = test_df[ds.feature_columns].reset_index(drop=True)
    y_val = val_df[ds.target].reset_index(drop=True) if val_df is not None else None
    X_val = (val_df[ds.feature_columns].reset_index(drop=True)
             if val_df is not None else None)
    y_calibration = (calibration_df[ds.target].reset_index(drop=True)
                     if calibration_df is not None else None)
    X_calibration = (calibration_df[ds.feature_columns].reset_index(drop=True)
                     if calibration_df is not None else None)

    numeric_columns = [
        c for c in X_train.columns
        if c not in ds.categorical_columns and pd.api.types.is_numeric_dtype(X_train[c])
    ]
    imputer = MedianImputer(columns=numeric_columns).fit(X_train)
    X_train_imp = imputer.transform(X_train)
    X_test_imp = imputer.transform(X_test)
    X_val_imp = imputer.transform(X_val) if X_val is not None else None
    X_calibration_imp = (imputer.transform(X_calibration)
                         if X_calibration is not None else None)

    binarizer = make_binarizer(cfg.binarization, n_bins=cfg.n_bins,
                               random_state=cfg.random_state,
                               cat_cols=ds.categorical_columns)
    X_train_bin = binarizer.fit_transform(X_train_imp, y_train)
    X_test_bin = binarizer.transform(X_test_imp)
    X_val_bin = binarizer.transform(X_val_imp) if X_val_imp is not None else None
    X_calibration_bin = (binarizer.transform(X_calibration_imp)
                         if X_calibration_imp is not None else None)

    return PreparedData(
        ds=ds, X_train=X_train_imp, X_test=X_test_imp,
        y_train=y_train, y_test=y_test,
        X_train_bin=X_train_bin, X_test_bin=X_test_bin,
        X_val=X_val_imp, y_val=y_val, X_val_bin=X_val_bin,
        X_calibration=X_calibration_imp, y_calibration=y_calibration,
        X_calibration_bin=X_calibration_bin,
        binarizer_spec=binarizer.spec.describe(),
        n_attributes=X_train_bin.shape[1],
        binarizer=binarizer,
    )


# --------------------------------------------------------------------------- #
# Core Neural FCA run                                                          #
# --------------------------------------------------------------------------- #
def run_pipeline(cfg: NFCAConfig, data_dir: str = "data/raw",
                 compute_stability: bool = False) -> Dict:
    """One full Neural FCA run; returns the fitted artifacts + metrics."""
    data = prepare_data(cfg, data_dir)

    lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train,
        algorithm=cfg.lattice_algo, max_intent_size=cfg.max_intent_size,
        min_extent_size=cfg.min_extent_size,
    )
    if cfg.use_stability or cfg.selection_metric == "stability":
        annotate_stability(lattice, data.X_train_bin.values)

    selected = select_top_concepts(
        lattice, metric=cfg.selection_metric, top_n=cfg.top_n,
        alpha=cfg.alpha, min_support=cfg.min_support,
        min_purity=cfg.min_purity, max_intent_size=None,
        strategy=cfg.selection_strategy,
    )
    cov = coverage_report(lattice, selected)

    net = build_network(
        lattice, selected, data.y_train,
        nonlinearity=cfg.nonlinearity, init_scheme=cfg.init_scheme,
        attention_head=cfg.gated_head, attributes=data.X_train_bin.columns,
        seed=cfg.random_state,
    )
    n_params_before = net.n_parameters

    if cfg.tune_threshold:
        calibration = prepare_data(cfg, data_dir, validation_fraction=0.25)
        if calibration.X_val_bin is None or calibration.y_val is None:
            raise RuntimeError("Threshold calibration requires a held-out validation split")
        calibration_lattice = compute_disjunctive_lattice(
            calibration.X_train_bin, calibration.y_train,
            algorithm=cfg.lattice_algo, max_intent_size=cfg.max_intent_size,
            min_extent_size=cfg.min_extent_size,
        )
        if cfg.use_stability or cfg.selection_metric == "stability":
            annotate_stability(calibration_lattice, calibration.X_train_bin.values)
        calibration_selected = select_top_concepts(
            calibration_lattice, metric=cfg.selection_metric, top_n=cfg.top_n,
            alpha=cfg.alpha, min_support=cfg.min_support,
            min_purity=cfg.min_purity, max_intent_size=None,
            strategy=cfg.selection_strategy,
        )
        probe = build_network(
            calibration_lattice, calibration_selected, calibration.y_train,
            nonlinearity=cfg.nonlinearity, init_scheme=cfg.init_scheme,
            attention_head=cfg.gated_head,
            attributes=calibration.X_train_bin.columns,
            seed=cfg.random_state,
        )
        probe.fit(calibration.X_train_bin, calibration.y_train,
                  n_epochs=cfg.n_epochs, lr=cfg.lr,
                  weight_decay=cfg.weight_decay, seed=cfg.random_state,
                  class_weight=cfg.class_weight)
        net.decision_threshold_ = probe.tune_threshold(
            calibration.X_val_bin, calibration.y_val)

    history = net.fit(data.X_train_bin, data.y_train,
                      n_epochs=cfg.n_epochs, lr=cfg.lr,
                      weight_decay=cfg.weight_decay, seed=cfg.random_state,
                      class_weight=cfg.class_weight)

    y_pred = net.predict(data.X_test_bin)
    y_prob = net.predict_proba(data.X_test_bin)[:, 1]
    metrics = compute_metrics(data.y_test, y_pred, y_prob)

    return {
        "config": cfg,
        "data": data,
        "lattice": lattice,
        "selected": selected,
        "coverage": cov,
        "network": net,
        "history": history,
        "metrics": metrics,
        "n_params": n_params_before,
        "row": {
            "model": f"NeuralFCA({cfg.tag})",
            **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
            "n_concepts": len(selected),
            "n_params": net.n_parameters,
            "n_connections": net.n_connections,
            "coverage": cov["coverage"],
            "avg_extent": cov["avg_extent_size"],
            "decision_threshold": net.decision_threshold_,
            "train_time_s": net.train_time_s,
        },
    }


def evaluate_nfca_on_bins(net, X_test_bin: pd.DataFrame, y_test: pd.Series) -> Dict:
    """Metrics of an already-fitted network on a binarized test split."""
    y_pred = net.predict(X_test_bin)
    y_prob = net.predict_proba(X_test_bin)[:, 1]
    return compute_metrics(np.asarray(y_test), y_pred, y_prob)


# --------------------------------------------------------------------------- #
# Sweep runners (Good / Excellent solution)                                    #
# --------------------------------------------------------------------------- #
def sweep_binarization(cfg: NFCAConfig,
                       strategies: Sequence[str] = ("fixed", "percentile",
                                                    "entropy", "domain"),
                       data_dir: str = "data/raw") -> pd.DataFrame:
    """Compare binarization strategies (README 'Good solution')."""
    rows = []
    for strat in strategies:
        c = replace(cfg, binarization=strat)
        data = prepare_data(c, data_dir)
        lattice = compute_disjunctive_lattice(
            data.X_train_bin, data.y_train, algorithm=c.lattice_algo,
            max_intent_size=c.max_intent_size, min_extent_size=c.min_extent_size)
        selected = select_top_concepts(lattice, metric=c.selection_metric,
                                       top_n=c.top_n, alpha=c.alpha)
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=c.nonlinearity, init_scheme=c.init_scheme,
                            attention_head=c.gated_head, attributes=data.X_train_bin.columns)
        net.fit(data.X_train_bin, data.y_train, n_epochs=c.n_epochs, lr=c.lr,
                seed=c.random_state)
        m = evaluate_nfca_on_bins(net, data.X_test_bin, data.y_test)
        rows.append({
            "strategy": strat, "|M|": data.n_attributes,
            "n_concepts_kept": len(lattice), "n_selected": len(selected),
            **{k: v for k, v in m.items() if k != "confusion_matrix"},
        })
        print(f"[binarization] {strat:10s} |M|={data.n_attributes:3d} "
              f"concepts={len(lattice):4d} F1={m['f1']:.3f}")
    return pd.DataFrame(rows)


def sweep_binarization_grid(cfg: NFCAConfig, data_dir: str = "data/raw",
                            grid: Optional[Sequence] = None) -> pd.DataFrame:
    """The full binarization grid ``scaling.BINARIZATION_GRID`` (strategy x
    number of bins): fixed / percentile / entropy at 2, 3, 4 bins plus the
    domain thresholds — the systematic version of the Good-solution
    binarization comparison."""
    from .scaling import BINARIZATION_GRID
    grid = list(grid) if grid is not None else BINARIZATION_GRID
    rows = []
    for strat, n_bins in grid:
        c = replace(cfg, binarization=strat, n_bins=max(2, int(n_bins)))
        data = prepare_data(c, data_dir)
        lattice = compute_disjunctive_lattice(
            data.X_train_bin, data.y_train, algorithm=c.lattice_algo,
            max_intent_size=c.max_intent_size, min_extent_size=c.min_extent_size)
        selected = select_top_concepts(lattice, metric=c.selection_metric,
                                       top_n=c.top_n, alpha=c.alpha)
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=c.nonlinearity, init_scheme=c.init_scheme,
                            attention_head=c.gated_head, attributes=data.X_train_bin.columns)
        net.fit(data.X_train_bin, data.y_train, n_epochs=c.n_epochs, lr=c.lr,
                seed=c.random_state)
        m = evaluate_nfca_on_bins(net, data.X_test_bin, data.y_test)
        rows.append({"strategy": strat, "n_bins": c.n_bins, "|M|": data.n_attributes,
                     "n_concepts_kept": len(lattice), "n_selected": len(selected),
                     **{k: v for k, v in m.items() if k != "confusion_matrix"}})
        print(f"[bin-grid] {strat:10s} bins={c.n_bins} |M|={data.n_attributes:3d} F1={m['f1']:.3f}")
    return pd.DataFrame(rows)


def sweep_selection_metrics(cfg: NFCAConfig, data_dir: str = "data/raw") -> pd.DataFrame:
    """Compare concept-selection metrics incl. weighted alpha variants and
    delta-stability (README 'Good solution')."""
    data = prepare_data(cfg, data_dir)
    lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train, algorithm=cfg.lattice_algo,
        max_intent_size=cfg.max_intent_size, min_extent_size=cfg.min_extent_size)
    annotate_stability(lattice, data.X_train_bin.values)

    runs = ([("f1", 0.5), ("purity", 0.5), ("stability", 0.5)]
            + [(f"weighted", a) for a in (0.25, 0.5, 0.75)])
    rows = []
    for metric, alpha in runs:
        selected = select_top_concepts(lattice, metric=metric, top_n=cfg.top_n,
                                       alpha=alpha)
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=cfg.nonlinearity, init_scheme=cfg.init_scheme,
                            attention_head=cfg.gated_head, attributes=data.X_train_bin.columns)
        net.fit(data.X_train_bin, data.y_train, n_epochs=cfg.n_epochs, lr=cfg.lr,
                seed=cfg.random_state)
        m = evaluate_nfca_on_bins(net, data.X_test_bin, data.y_test)
        cov = coverage_report(lattice, selected)
        avg_purity = float(np.mean([lattice[i].purity() for i in selected])) if selected else 0.0
        rows.append({
            "metric": metric, "alpha": alpha, "n_selected": len(selected),
            "avg_purity": avg_purity, "coverage": cov["coverage"],
            **{k: v for k, v in m.items() if k != "confusion_matrix"},
        })
        print(f"[selection] {metric:10s} a={alpha:.2f} F1={m['f1']:.3f} cov={cov['coverage']:.2f}")
    return pd.DataFrame(rows)


def sweep_selection_strategy(cfg: NFCAConfig, data_dir: str = "data/raw",
                             strategies: Sequence[str] = ("topn", "diverse"),
                             metric: str = "f1") -> pd.DataFrame:
    """Ranking strategy ablation: plain top-N vs the diversity-aware greedy
    (the project's improved selection) with interpretability proxies."""
    data = prepare_data(cfg, data_dir)
    lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train, algorithm=cfg.lattice_algo,
        max_intent_size=cfg.max_intent_size, min_extent_size=cfg.min_extent_size)
    rows = []
    for strategy in strategies:
        selected = select_top_concepts(lattice, metric=metric, top_n=cfg.top_n,
                                       alpha=cfg.alpha, strategy=strategy)
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=cfg.nonlinearity, init_scheme=cfg.init_scheme,
                            attention_head=cfg.gated_head, attributes=data.X_train_bin.columns)
        net.fit(data.X_train_bin, data.y_train, n_epochs=cfg.n_epochs, lr=cfg.lr,
                seed=cfg.random_state)
        m = evaluate_nfca_on_bins(net, data.X_test_bin, data.y_test)
        cov = coverage_report(lattice, selected)
        proxies = interpretability_proxies(lattice, selected)
        rows.append({"strategy": strategy, "metric": metric, "n_selected": len(selected),
                     "coverage": cov["coverage"], **proxies,
                     **{k: v for k, v in m.items() if k != "confusion_matrix"}})
        print(f"[strategy] {strategy:8s} F1={m['f1']:.3f} cov={cov['coverage']:.2f} "
              f"jaccard={proxies['avg_pairwise_jaccard']:.2f}")
    return pd.DataFrame(rows)


def sweep_activations(cfg: NFCAConfig, data_dir: str = "data/raw") -> pd.DataFrame:
    """Compare activation functions: sigmoid / ReLU / GELU / tanh / softmax."""
    rows = []
    for act in ("sigmoid", "relu", "gelu", "tanh", "softmax"):
        c = replace(cfg, nonlinearity=act)
        out = run_pipeline(c, data_dir)
        rows.append({
            "activation": act,
            **{k: v for k, v in out["metrics"].items() if k != "confusion_matrix"},
            "final_loss": out["history"]["loss"][-1],
            "train_acc": out["history"]["acc"][-1],
        })
        print(f"[activation] {act:8s} F1={out['metrics']['f1']:.3f}")
    return pd.DataFrame(rows)


def sweep_initialization(cfg: NFCAConfig, data_dir: str = "data/raw") -> pd.DataFrame:
    """Random vs conditional-probability initialization (plain and normalized)."""
    rows = []
    for init in ("random", "condprob", "condprob_normalized"):
        c = replace(cfg, init_scheme=init)
        out = run_pipeline(c, data_dir)
        rows.append({
            "init": init,
            **{k: v for k, v in out["metrics"].items() if k != "confusion_matrix"},
            "final_loss": out["history"]["loss"][-1],
            "train_acc": out["history"]["acc"][-1],
        })
        print(f"[init] {init:15s} F1={out['metrics']['f1']:.3f}")
    return pd.DataFrame(rows)


def sweep_n_concepts(cfg: NFCAConfig, data_dir: str = "data/raw",
                     n_grid: Sequence[int] = (4, 10, 20, 30)) -> pd.DataFrame:
    """Compare concept budgets on validation data without inspecting the test.

    Includes quality and interpretability proxies from the README's
    ``Interpretability Analysis`` section.
    """
    data = prepare_data(cfg, data_dir, validation_fraction=0.25)
    if data.X_val_bin is None or data.y_val is None:
        raise RuntimeError("Concept-budget comparison requires validation data")
    lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train, algorithm=cfg.lattice_algo,
        max_intent_size=cfg.max_intent_size, min_extent_size=cfg.min_extent_size)
    rows = []
    for n in n_grid:
        selected = select_top_concepts(lattice, metric=cfg.selection_metric,
                                       top_n=n, alpha=cfg.alpha)
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=cfg.nonlinearity, init_scheme=cfg.init_scheme,
                            attention_head=cfg.gated_head, attributes=data.X_train_bin.columns)
        net.fit(data.X_train_bin, data.y_train, n_epochs=cfg.n_epochs, lr=cfg.lr,
                seed=cfg.random_state)
        m = net.evaluate(data.X_val_bin, data.y_val)
        cov = coverage_report(lattice, selected)
        proxies = interpretability_proxies(lattice, selected)
        rows.append({
            "N": n, "n_selected": len(selected), "coverage": cov["coverage"],
            "avg_purity": proxies["avg_max_purity"], "avg_intent_size": proxies["avg_intent_size"],
            "frac_clean_concepts": proxies["frac_clean"],
            "avg_pairwise_jaccard": proxies["avg_pairwise_jaccard"],
            "n_attributes_used": proxies["n_attributes_used"],
            "val_f1": m["f1"], "val_accuracy": m["accuracy"],
        })
        print(f"[N] N={n:2d} val F1={m['f1']:.3f} cov={cov['coverage']:.2f} "
              f"clean={proxies['frac_clean']:.2f}")
    return pd.DataFrame(rows)


def choose_n_on_validation(cfg: NFCAConfig, data_dir: str = "data/raw",
                           n_grid: Sequence[int] = (4, 10, 20, 30),
                           val_fraction: float = 0.25) -> Dict:
    """Choose the concept budget N on a stratified *validation* split of the
    train data instead of on the test set (README 'Typical Mistakes': choose N
    on validation; monitor the validation curve).

    For every N the network is fitted on the fit-part only and scored on the
    validation part.  This diagnostic does not touch the test split; the
    final refit and test evaluation are handled by
    :func:`select_best_on_validation` after configuration selection.
    """
    validation_data = prepare_data(
        cfg, data_dir, validation_fraction=val_fraction,
    )
    if validation_data.X_val_bin is None or validation_data.y_val is None:
        raise RuntimeError("N selection requires a held-out validation split")
    lattice = compute_disjunctive_lattice(
        validation_data.X_train_bin, validation_data.y_train, algorithm=cfg.lattice_algo,
        max_intent_size=cfg.max_intent_size, min_extent_size=cfg.min_extent_size)
    X_fit, y_fit = validation_data.X_train_bin, validation_data.y_train
    X_val, y_val = validation_data.X_val_bin, validation_data.y_val

    rows = []
    for n in n_grid:
        selected = select_top_concepts(lattice, metric=cfg.selection_metric,
                                       top_n=n, alpha=cfg.alpha)
        net = build_network(lattice, selected, y_fit, nonlinearity=cfg.nonlinearity,
                            init_scheme=cfg.init_scheme, attention_head=cfg.gated_head,
                            attributes=X_fit.columns, seed=cfg.random_state)
        net.fit(X_fit, y_fit, n_epochs=cfg.n_epochs, lr=cfg.lr, seed=cfg.random_state)
        m_val = net.evaluate(X_val, y_val)
        cov = coverage_report(lattice, selected)
        rows.append({"N": len(selected), "val_f1": m_val["f1"],
                     "val_accuracy": m_val["accuracy"],
                     "coverage_train": cov["coverage"], "params": net.n_parameters})
        print(f"[val-N] N={len(selected):2d} val F1={m_val['f1']:.3f} cov={cov['coverage']:.2f}")
    curve = pd.DataFrame(rows)
    best_n = int(curve.loc[curve["val_f1"].idxmax(), "N"])
    best = curve.loc[curve["val_f1"].idxmax()]
    print(f"[val-N] validation-selected N={best_n} (F1={best['val_f1']:.3f})")
    return {"curve": curve, "best_n": best_n,
            "row": {"model": f"NeuralFCA(validation-selected N={best_n})",
                    "val_f1": float(best["val_f1"]),
                    "val_accuracy": float(best["val_accuracy"]),
                    "coverage_train": float(best["coverage_train"]),
                    "params": int(best["params"])} }


def stability_across_splits(cfg: NFCAConfig, data_dir: str = "data/raw",
                            seeds: Sequence[int] = (42, 7, 2026)) -> pd.DataFrame:
    """Repeat the FULL comparison (baselines + Neural FCA) over >= 3 splits;
    returns per-run rows (means/stds via ``evaluation.aggregate_runs``).
    Neural FCA runs through ``run_pipeline`` so stability always reflects the
    adopted default configuration (threshold tuning included)."""
    frames = []
    for seed in seeds:
        c = replace(cfg, random_state=seed)
        data = prepare_data(c, data_dir)
        base = run_baselines(data.X_train, data.y_train,
                             data.X_test, data.y_test, random_state=seed,
                             categorical_columns=data.ds.categorical_columns)["table"]
        base.insert(0, "seed", seed)
        frames.append(base)

        out = run_pipeline(c, data_dir)
        m = out["metrics"]
        frames.append(pd.DataFrame([{
            "seed": seed, "model": "NeuralFCA",
            **{k: v for k, v in m.items() if k != "confusion_matrix"},
        }]))
        print(f"[split] seed={seed} done "
              f"(NeuralFCA F1={m['f1']:.3f})")
    return pd.concat(frames, ignore_index=True)


def sweep_epochs(cfg: NFCAConfig, data_dir: str = "data/raw",
                 epoch_grid: Sequence[int] = (1000, 2000, 3000, 5000, 10000)) -> pd.DataFrame:
    """Effect of the training length (README 'Typical Mistakes': Neural FCA
    often needs 2 000-10 000 epochs; monitor the curve)."""
    rows = []
    for n_epochs in epoch_grid:
        c = replace(cfg, n_epochs=n_epochs)
        out = run_pipeline(c, data_dir)
        rows.append({
            "n_epochs": n_epochs,
            **{k: v for k, v in out["metrics"].items() if k != "confusion_matrix"},
            "final_train_loss": out["history"]["loss"][-1],
            "train_acc": out["history"]["acc"][-1],
            "train_time_s": out["network"].train_time_s,
        })
        print(f"[epochs] {n_epochs:6d} F1={out['metrics']['f1']:.3f} "
              f"loss={out['history']['loss'][-1]:.4f}")
    return pd.DataFrame(rows)


def ablation_gating(cfg: NFCAConfig, data_dir: str = "data/raw") -> pd.DataFrame:
    """Architectural ablation: standard head vs concept-gated attention head
    (the modification), for both initialization schemes."""
    rows = []
    for gated in (False, True):
        for init in ("random", "condprob"):
            c = replace(cfg, gated_head=gated, init_scheme=init)
            out = run_pipeline(c, data_dir)
            rows.append({
                "gated": gated, "init": init,
                **{k: v for k, v in out["metrics"].items() if k != "confusion_matrix"},
                "train_time_s": out["network"].train_time_s,
            })
            print(f"[gating] gated={gated} init={init} F1={out['metrics']['f1']:.3f}")
    return pd.DataFrame(rows)


def run_secondary_dataset(cfg: NFCAConfig, data_dir: str = "data/raw",
                          dataset: str = "breast_cancer",
                          n_bins: int = 2) -> Dict:
    """Condensed run on the second dataset: baselines + Neural FCA.

    The dataset may be numeric-only (Breast Cancer) or mixed-type (Titanic).
    Baselines and Neural FCA use the same fixed split; Neural FCA delegates to
    ``run_pipeline`` so validation-based threshold calibration is isolated.
    """
    c = replace(cfg, dataset=dataset, n_bins=n_bins)
    out = run_pipeline(c, data_dir)
    data = out["data"]
    base = run_baselines(data.X_train, data.y_train, data.X_test, data.y_test,
                         random_state=c.random_state,
                         categorical_columns=data.ds.categorical_columns)["table"]
    m = out["metrics"]
    nfca_row = {"model": "NeuralFCA", **{k: v for k, v in m.items() if k != "confusion_matrix"}}
    table = pd.concat([base, pd.DataFrame([nfca_row])], ignore_index=True)
    print(f"[dataset] {dataset} F1={m['f1']:.3f}")
    return {**out, "table": table}


# --------------------------------------------------------------------------- #
# Improvement levers: two-sided concept selection, balanced class loss,
# validation-tuned decision threshold, deeper k-level diagram, diverse
# selection, and a seed ensemble — quantified by sweep_improvements and
# combined protocol-cleanly by select_best_on_validation.
# --------------------------------------------------------------------------- #
IMPROVEMENT_VARIANTS = [
    ("default (one-sided F1 selection)", {}),
    ("two-sided selection: f1_any", {"selection_metric": "f1_any"}),
    ("two-sided selection: weighted_any@0.50", {"selection_metric": "weighted_any@0.50"}),
    ("two-sided selection: weighted_any@0.75", {"selection_metric": "weighted_any@0.75"}),
    ("two-sided selection: purity_any", {"selection_metric": "purity_any"}),
]


def _improvement_row(label: str, cfg_: NFCAConfig, out: Dict) -> Dict:
    return {"variant": label, "config": cfg_.tag,
            **{k: v for k, v in out["metrics"].items() if k != "confusion_matrix"},
            "n_selected": len(out["selected"]),
            "coverage": out["coverage"]["coverage"],
            "params": out["network"].n_parameters,
            "decision_threshold": out["network"].decision_threshold_,
            "train_time_s": out["network"].train_time_s}


def sweep_improvements(cfg: NFCAConfig, data_dir: str = "data/raw") -> pd.DataFrame:
    """Quantify every improvement lever on the fixed split (analysis view —
    the protocol-clean choice is made by ``select_best_on_validation``).
    The levers are isolated from the adopted default (which already tunes the
    decision threshold) by switching threshold tuning off in the base rows."""
    cfg = replace(cfg, tune_threshold=False)
    rows = []
    for label, over in IMPROVEMENT_VARIANTS:
        c = replace(cfg, **over)
        out = run_pipeline(c, data_dir)
        rows.append(_improvement_row(label, c, out))
        print(f"[improve] {label:42s} F1={out['metrics']['f1']:.3f}")

    extra = [
        ("adopted default: + tuned threshold", {"tune_threshold": True}),
        ("default + balanced class loss", {"class_weight": "balanced"}),
        ("default + tuned threshold", {"tune_threshold": True}),
        ("f1_any + balanced loss + threshold", {"selection_metric": "f1_any",
                                                "class_weight": "balanced",
                                                "tune_threshold": True}),
        ("weighted_any@0.50 + both levers", {"selection_metric": "weighted_any@0.50",
                                             "class_weight": "balanced",
                                             "tune_threshold": True}),
        ("deeper diagram k=4 (default selection)", {"max_intent_size": 4}),
        ("k=4 + weighted_any@0.50", {"max_intent_size": 4,
                                     "selection_metric": "weighted_any@0.50"}),
        ("diverse selection on weighted_any@0.50", {"selection_metric": "weighted_any@0.50",
                                                    "selection_strategy": "diverse"}),
    ]
    for label, over in extra:
        c = replace(cfg, **over)
        out = run_pipeline(c, data_dir)
        rows.append(_improvement_row(label, c, out))
        print(f"[improve] {label:42s} F1={out['metrics']['f1']:.3f}")

    ens = fit_ensemble(cfg, data_dir)
    rows.append(ens["row"])
    return pd.DataFrame(rows)


class ConceptEnsemble:
    """Average the class probabilities of several concept networks trained
    identically except for the torch seed (seed bagging).  Every member stays
    fully interpretable; the ensemble only reduces variance."""

    def __init__(self, members: Sequence):
        self.members = list(members)
        self.train_time_s = float(sum(m.train_time_s for m in self.members))
        self.n_parameters = int(sum(m.n_parameters for m in self.members))

    def predict_proba(self, X_bin: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_proba(X_bin) for m in self.members], axis=0)

    def predict(self, X_bin: pd.DataFrame):
        return self.members[0].class_values[self.predict_proba(X_bin).argmax(axis=1)]

    def evaluate(self, X_bin: pd.DataFrame, y) -> Dict:
        proba = self.predict_proba(X_bin)
        return compute_metrics(np.asarray(y), self.predict(X_bin),
                               proba[:, self.members[0].positive_class])


def fit_ensemble(cfg: NFCAConfig, data_dir: str = "data/raw",
                 seeds: Sequence[int] = (42, 7, 2026)) -> Dict:
    """Train one concept network per torch seed on the SAME split and the SAME
    selected concepts, and return their probability-averaging ensemble.

    Members are initialized with ``init_scheme="random"`` on purpose: with the
    conditional-probability initialization full-batch Adam training is
    deterministic, so different seeds would produce *identical* members and
    the ensemble would degenerate to a single network.  Random restarts are
    the classic seed-bagging lever; the lattice structure (edges, intents)
    stays fully interpretable in every member."""
    data = prepare_data(cfg, data_dir)
    lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train, algorithm=cfg.lattice_algo,
        max_intent_size=cfg.max_intent_size, min_extent_size=cfg.min_extent_size)
    selected = select_top_concepts(lattice, metric=cfg.selection_metric,
                                   top_n=cfg.top_n, alpha=cfg.alpha,
                                   strategy=cfg.selection_strategy)
    members = []
    for s in seeds:
        net = build_network(lattice, selected, data.y_train,
                            nonlinearity=cfg.nonlinearity, init_scheme="random",
                            attention_head=cfg.gated_head,
                            attributes=data.X_train_bin.columns, seed=s)
        net.fit(data.X_train_bin, data.y_train, n_epochs=cfg.n_epochs, lr=cfg.lr, seed=s)
        members.append(net)
        print(f"[ensemble]   seed={s}  test F1={net.evaluate(data.X_test_bin, data.y_test)['f1']:.3f}")
    ens = ConceptEnsemble(members)
    m = ens.evaluate(data.X_test_bin, data.y_test)
    print(f"[ensemble]   {len(members)} members -> test F1={m['f1']:.3f}")
    return {"ensemble": ens, "metrics": m,
            "row": {"variant": f"seed ensemble ({len(members)} random-init members)",
                    **{k: v for k, v in m.items() if k != "confusion_matrix"},
                    "n_selected": len(selected), "coverage": None,
                    "params": ens.n_parameters,
                    "decision_threshold": None,
                    "train_time_s": ens.train_time_s}}


def select_best_on_validation(cfg: NFCAConfig, data_dir: str = "data/raw",
                              val_fraction: float = 0.25,
                              validation_repeats: int = 3,
                              evaluate_final_test: bool = False,
                              candidates: Optional[Sequence[Tuple[str, dict]]] = None) -> Dict:
    """Protocol-clean model selection (README: 'choose N on validation',
    generalized to the whole configuration): every candidate is fitted on the
    fit-part of a stratified train split and scored on the validation part;
    the validation winner is refitted on the full train split.  The test set
    remains untouched unless ``evaluate_final_test=True`` is requested.
    Preprocessing, lattice construction, and
    concept selection use only the fit partition. Threshold-tuning candidates
    calibrate on a separate inner calibration partition, not the validation
    partition used to compare candidates."""
    if validation_repeats < 1:
        raise ValueError("validation_repeats must be at least one")
    cfg = replace(cfg, tune_threshold=False)
    if candidates is None:
        candidates = [
            ("default (F1, N=30)", {}),
            ("default + balanced class loss", {"class_weight": "balanced"}),
            ("default + tuned threshold", {"tune_threshold": True}),
            ("default + tuned threshold + N=4", {"top_n": 4,
                                                   "tune_threshold": True}),
            ("default + tuned threshold + N=10", {"top_n": 10,
                                                    "tune_threshold": True}),
            ("default + tuned threshold + N=20", {"top_n": 20,
                                                    "tune_threshold": True}),
            ("purity_any + tuned threshold", {"selection_metric": "purity_any",
                                                "tune_threshold": True}),
            ("f1_any + tuned threshold", {"selection_metric": "f1_any",
                                            "tune_threshold": True}),
        ]
    split_results: Dict[str, List[Dict]] = {label: [] for label, _ in candidates}
    for repeat in range(validation_repeats):
        validation_data = prepare_data(
            cfg, data_dir, validation_fraction=val_fraction,
            calibration_fraction=0.2,
            validation_random_state=cfg.random_state + 17 * repeat,
        )
        if (validation_data.X_val_bin is None or validation_data.y_val is None
                or validation_data.X_calibration_bin is None
                or validation_data.y_calibration is None):
            raise RuntimeError(
                "Model selection requires separate fit, calibration, and validation sets"
            )
        X_fit, y_fit = validation_data.X_train_bin, validation_data.y_train
        X_calibration = validation_data.X_calibration_bin
        y_calibration = validation_data.y_calibration
        X_val, y_val = validation_data.X_val_bin, validation_data.y_val
        lattice = compute_disjunctive_lattice(
            X_fit, y_fit, algorithm=cfg.lattice_algo,
            max_intent_size=cfg.max_intent_size,
            min_extent_size=cfg.min_extent_size)
        if (cfg.use_stability
                or any(over.get("selection_metric", cfg.selection_metric) == "stability"
                       for _, over in candidates)):
            annotate_stability(lattice, X_fit.values)

        for label, over in candidates:
            c = replace(cfg, **over)
            selected = select_top_concepts(
                lattice, metric=c.selection_metric, top_n=c.top_n, alpha=c.alpha,
                min_support=c.min_support, min_purity=c.min_purity,
                strategy=c.selection_strategy)
            net = build_network(
                lattice, selected, y_fit, nonlinearity=c.nonlinearity,
                init_scheme=c.init_scheme, attention_head=c.gated_head,
                attributes=X_fit.columns, seed=c.random_state + repeat)
            net.fit(X_fit, y_fit, n_epochs=c.n_epochs, lr=c.lr,
                    seed=c.random_state + repeat, class_weight=c.class_weight)
            if c.tune_threshold:
                net.decision_threshold_ = net.tune_threshold(
                    X_calibration, y_calibration)
            val_metrics = net.evaluate(X_val, y_val)
            split_results[label].append({
                "N": len(selected), "val_f1": val_metrics["f1"],
                "val_accuracy": val_metrics["accuracy"],
                "decision_threshold": net.decision_threshold_,
                "params": net.n_parameters,
            })

    rows, probes = [], {}
    for label, over in candidates:
        values = split_results[label]
        rows.append({
            "variant": label,
            "N": int(round(np.mean([v["N"] for v in values]))),
            "val_f1": float(np.mean([v["val_f1"] for v in values])),
            "val_f1_std": float(np.std([v["val_f1"] for v in values], ddof=0)),
            "val_accuracy": float(np.mean([v["val_accuracy"] for v in values])),
            "decision_threshold": (float(np.median([
                v["decision_threshold"] for v in values
                if v["decision_threshold"] is not None]))
                if any(v["decision_threshold"] is not None for v in values) else np.nan),
            "params": int(round(np.mean([v["params"] for v in values]))),
        })
        probes[label] = replace(cfg, **over)
    table = pd.DataFrame(rows).sort_values(
        ["val_f1", "val_f1_std"], ascending=[False, True]).reset_index(drop=True)
    best_label = str(table.loc[0, "variant"])
    best_cfg = probes[best_label]

    data = prepare_data(cfg, data_dir)
    final_lattice = compute_disjunctive_lattice(
        data.X_train_bin, data.y_train, algorithm=best_cfg.lattice_algo,
        max_intent_size=best_cfg.max_intent_size,
        min_extent_size=best_cfg.min_extent_size,
    )
    if best_cfg.use_stability or best_cfg.selection_metric == "stability":
        annotate_stability(final_lattice, data.X_train_bin.values)
    selected = select_top_concepts(final_lattice, metric=best_cfg.selection_metric,
                                   top_n=best_cfg.top_n, alpha=best_cfg.alpha,
                                   min_support=best_cfg.min_support,
                                   min_purity=best_cfg.min_purity,
                                   strategy=best_cfg.selection_strategy)
    final = build_network(final_lattice, selected, data.y_train,
                          nonlinearity=best_cfg.nonlinearity,
                          init_scheme=best_cfg.init_scheme,
                          attention_head=best_cfg.gated_head,
                          attributes=data.X_train_bin.columns,
                          seed=best_cfg.random_state)
    history = final.fit(data.X_train_bin, data.y_train, n_epochs=best_cfg.n_epochs,
                        lr=best_cfg.lr, seed=best_cfg.random_state,
                        class_weight=best_cfg.class_weight)
    if best_cfg.tune_threshold:
        threshold = table.loc[table["variant"] == best_label,
                              "decision_threshold"].iloc[0]
        final.decision_threshold_ = float(threshold)
    m = (evaluate_nfca_on_bins(final, data.X_test_bin, data.y_test)
         if evaluate_final_test else None)
    final_row = {"model": f"NeuralFCA (validation-selected: {best_label})",
                 "variant": f"VALIDATION-CHOSEN: {best_label}",
                 "val_f1_mean": float(table.loc[table["variant"] == best_label,
                                                  "val_f1"].iloc[0]),
                 "decision_threshold": final.decision_threshold_,
                 "params": final.n_parameters}
    if m is not None:
        final_row.update({k: v for k, v in m.items() if k != "confusion_matrix"})
        print(f"[val-select] chosen: {best_label} -> test F1={m['f1']:.3f}")
    else:
        print(f"[val-select] chosen on validation: {best_label}; test untouched")
    return {"table": table, "best_tag": best_label, "final_row": final_row,
            "network": final, "lattice": final_lattice, "selected": selected,
            "data": data, "config": best_cfg, "metrics": m, "history": history,
            "coverage": coverage_report(final_lattice, selected)}
