"""Self-checks for the parts of the pipeline the Pima run never exercises.

Covers the README 'Basic solution' items that need *mixed feature types*
(categorical one-hot, rare-level merging, unchanged binaries), the direct
lattice enumerator (vs a brute-force closure test), the conditional-probability
weight initialization (vs the README formulas) and the N <= 30 budget guard.

Run from the repository root either way:

    python tests/test_scaling_and_data.py     # dependency-free runner
    python -m pytest tests                    # if pytest is installed
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import run_baselines  # noqa: E402
from src.data import (Dataset, make_tabular_views, stratified_split,
                      validation_indices)  # noqa: E402
from src.context import compute_disjunctive_lattice  # noqa: E402
from src.network_builder import build_network  # noqa: E402
from src.concept_selection import select_top_concepts  # noqa: E402
from src.evaluation import compute_metrics  # noqa: E402
from src.scaling import make_binarizer  # noqa: E402
from src.train_eval import (NFCAConfig, choose_n_on_validation, prepare_data,
                            nested_cross_validate, run_pipeline,
                            select_best_on_validation)  # noqa: E402


def test_binarizer_routes_feature_types():
    """numeric -> interval bins, categorical -> one-hot (rare -> other,
    missing -> missing level), binary -> unchanged; everything fitted on the
    train split only."""
    train = pd.DataFrame({
        "num": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "cat": ["a", "a", "a", "a", "a", "b", "b", "b", "rare", "rare"],
        "flag": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    b = make_binarizer("percentile", n_bins=2, min_category_freq=0.25)
    Xb = b.fit_transform(train, y)
    cols = list(Xb.columns)

    assert sum(c.startswith("num ") for c in cols) == 2, cols          # 2 interval bins
    assert "cat=a" in cols and "cat=b" in cols, cols                   # frequent levels one-hot
    assert "cat=other" in cols, cols                                   # 'rare' (20% < 25%) merged
    assert not any(c.startswith("cat=rare") for c in cols), cols
    assert "flag=1" in cols and not any(c.startswith("flag ") for c in cols), cols  # unchanged

    # unseen category on the test split maps to 'other' without new columns
    test = train.copy()
    test.loc[0, "cat"] = "never-seen"
    Xb_test = b.transform(test)
    assert set(Xb_test.columns) == set(cols)
    assert bool(Xb_test.loc[0, "cat=other"]) and not bool(Xb_test.loc[0, "cat=a"])

    # missing values: numeric imputed with the train median, categorical -> 'cat=other'
    miss = train.copy()
    miss.loc[1, "num"] = np.nan
    miss.loc[2, "cat"] = np.nan
    Xb_miss = b.transform(miss)
    assert not Xb_miss.isna().any().any()


def test_empty_bins_are_dropped():
    """A cut that collides (all values equal) yields an empty/all-true bin,
    which fit_transform removes — an always-false attribute would corrupt the
    lattice closure test. With a single category the whole context saturates
    and *every* attribute disappears; with two categories only the collapsed
    numeric attribute vanishes."""
    train = pd.DataFrame({"num": [5.0] * 10, "cat": ["a", "b"] * 5})
    y = pd.Series([0, 1] * 5)
    b = make_binarizer("percentile", n_bins=3)
    Xb = b.fit_transform(train, y)
    assert list(Xb.columns) == ["cat=a", "cat=b"], list(Xb.columns)
    assert "num (any)" not in Xb.columns

    solo = pd.DataFrame({"num": [5.0] * 10, "cat": ["a"] * 10})
    Xs = make_binarizer("percentile", n_bins=3).fit_transform(solo, y)
    assert Xs.shape[1] == 0                                   # everything constant -> dropped


def test_make_tabular_views_aligns_levels():
    """Baseline one-hot views use the *train* levels for both splits."""
    train = pd.DataFrame({"num": [1.0, 2, 3, 4], "cat": ["a", "a", "b", "b"]})
    test = pd.DataFrame({"num": [5.0, 6], "cat": ["a", "zzz"]})       # 'zzz' unseen
    tr_view, te_view = make_tabular_views(train, test, categorical_columns=["cat"])
    assert list(tr_view.columns) == list(te_view.columns)
    assert "cat=a" in tr_view.columns and "cat=b" in tr_view.columns
    assert float(te_view.loc[1, "cat=a"]) == 0.0                      # unseen -> no level fires


def test_mixed_type_pipeline_preprocessing_isolated_from_validation():
    """Mixed-type columns work end-to-end, with all learned transforms fit on
    the fit partition rather than validation/calibration/test rows."""
    n = 120
    frame = pd.DataFrame({
        "signal": np.linspace(1.0, 120.0, n),
        "category": np.tile(["north", "south", "west"], n // 3),
        "class_code": np.tile([1, 2, 3], n // 3),
        "target": np.tile([0, 1], n // 2),
    })
    frame.loc[5, "signal"] = np.nan
    frame.loc[8, "category"] = None
    frame.loc[::7, "class_code"] = np.nan
    dataset = Dataset(
        name="synthetic",
        display_name="Synthetic mixed data",
        df=frame,
        target="target",
        positive_label=1,
        negative_label=0,
        positive_name="positive",
        negative_name="negative",
        categorical_columns=["category", "class_code"],
    )
    cfg = NFCAConfig(dataset="synthetic", n_bins=2, random_state=13)

    with patch("src.train_eval.get_dataset", return_value=dataset):
        data = prepare_data(
            cfg, validation_fraction=0.25, calibration_fraction=0.2,
        )

    assert data.X_val is not None and data.y_val is not None and data.X_val_bin is not None
    assert (data.X_calibration is not None and data.y_calibration is not None
            and data.X_calibration_bin is not None)
    assert len(data.X_train) + len(data.X_calibration) + len(data.X_val) == 90
    assert data.binarizer is not None
    assert data.binarizer.kinds_ == {
        "signal": "numeric", "category": "categorical", "class_code": "categorical",
    }
    assert data.X_train["class_code"].isna().any()
    assert not data.X_train_bin.isna().any().any()
    assert not data.X_val_bin.isna().any().any()
    assert "class_code=1.0" in data.X_train_bin.columns
    assert "class_code=missing" in data.X_train_bin.columns

    outer_train, _ = stratified_split(frame, "target", test_size=0.25, random_state=13)
    fitval_idx, _ = validation_indices(
        outer_train["target"], fraction=0.25, random_state=13,
    )
    fitval = outer_train.iloc[fitval_idx].reset_index(drop=True)
    fit_idx, _ = validation_indices(
        fitval["target"], fraction=0.2, random_state=14,
    )
    fit = fitval.iloc[fit_idx]
    median = fit["signal"].median()
    expected_cut = np.quantile(fit["signal"].fillna(median), 0.5)
    assert np.isclose(data.binarizer.cuts_["signal"][0], expected_cut)

    baselines = run_baselines(
        data.X_train, data.y_train, data.X_test, data.y_test,
        random_state=13, categorical_columns=dataset.categorical_columns,
    )["table"]
    assert len(baselines) >= 6

    quick_cfg = NFCAConfig(
        dataset="synthetic", n_bins=2, max_intent_size=2, min_extent_size=1,
        top_n=5, n_epochs=3, random_state=13,
    )
    with patch("src.train_eval.get_dataset", return_value=dataset):
        result = run_pipeline(quick_cfg)
    assert result["network"].decision_threshold_ is not None
    assert result["network"].n_concepts <= 5

    with patch("src.train_eval.get_dataset", return_value=dataset):
        n_result = choose_n_on_validation(
            quick_cfg, n_grid=(4,), val_fraction=0.25,
        )
    assert n_result["best_n"] == 4

    with patch("src.train_eval.get_dataset", return_value=dataset):
        selection_result = select_best_on_validation(
            quick_cfg, val_fraction=0.25,
            candidates=[("threshold", {"tune_threshold": True})],
        )
    assert selection_result["best_tag"] == "threshold"
    assert selection_result["network"].decision_threshold_ is not None


def test_direct_lattice_matches_bruteforce_closure():
    """The direct k-level enumerator must return exactly the closed intents of
    size <= k, checked against the closure rule on a random context:
    B (with OR-extent) is closed <=> every attribute outside B occurs in at
    least one object that has no attribute of B."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.random((25, 5)) < 0.45,
                     columns=[f"m{i}" for i in range(5)]).astype(bool)
    X = X.loc[:, X.any(axis=0)]                        # every attribute occurs
    y = pd.Series(rng.integers(0, 2, len(X)))
    arr = X.to_numpy()
    m = arr.shape[1]

    def closed(subset: frozenset) -> bool:
        rows_with = arr[:, sorted(subset)].any(axis=1) if subset else np.zeros(len(X), bool)
        return all(arr[~rows_with, j].any() for j in range(m) if j not in subset)

    brute = {S for size in (1, 2, 3)
             for S in (frozenset(c) for c in __import__("itertools").combinations(range(m), size))
             if closed(S)}

    lat = compute_disjunctive_lattice(X, y, max_intent_size=3, min_extent_size=1)
    direct = {frozenset(X.columns.get_loc(a) for a in c.intent) for c in lat}
    assert direct == brute, (sorted(map(sorted, direct - brute)), sorted(map(sorted, brute - direct)))


def test_covering_relations_include_non_single_attribute_steps():
    """Hasse edges can skip an attribute when intermediate subsets are not closed."""
    rng = np.random.default_rng(26)
    X = pd.DataFrame(rng.random((24, 5)) < 0.42,
                     columns=[f"m{i}" for i in range(5)]).astype(bool)
    y = pd.Series(np.arange(len(X)) % 2)
    lattice = compute_disjunctive_lattice(
        X, y, max_intent_size=3, min_extent_size=1,
    )
    intents = {i: concept.intent for i, concept in enumerate(lattice.concepts)}
    expected = {
        (sub, sup)
        for sub, sub_intent in intents.items()
        for sup, super_intent in intents.items()
        if sub_intent < super_intent
        and not any(sub_intent < middle < super_intent for middle in intents.values())
    }

    assert set(lattice.covering_pairs()) == expected
    assert any(len(intents[sup] - intents[sub]) > 1 for sub, sup in expected)

    network = build_network(
        lattice, list(range(len(lattice))), y, nonlinearity="sigmoid",
        init_scheme="condprob", attention_head=False, attributes=X.columns,
    )
    flat_by_concept = {spec.concept_index: spec.flat_index for spec in network.specs}
    expected_network_edges = {
        (flat_by_concept[sub], flat_by_concept[sup]) for sub, sup in expected
    }
    assert set(network.sub_poset()) == expected_network_edges


def test_condprob_initialization_matches_readme_formulas():
    """w(m->C)=1, w(Ci->Cj)=|Aj|/|Ai|, w(C->class)=purity — on a tiny lattice."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.random((40, 6)) < 0.4,
                     columns=[f"a{i}" for i in range(6)]).astype(bool)
    y = pd.Series(rng.integers(0, 2, len(X)))
    lat = compute_disjunctive_lattice(X, y, max_intent_size=2, min_extent_size=3)
    sel = select_top_concepts(lat, metric="f1", top_n=5)
    net = build_network(lat, sel, y, nonlinearity="sigmoid", init_scheme="condprob",
                        attention_head=False, attributes=X.columns, seed=0)

    extent_of = {c.index: c.extent_size for c in lat.concepts}
    spec_of = {s.name: s for s in net.specs}
    edges = net.edge_table()

    attr_rows = edges[edges["kind"] == "attribute->concept"]
    for r in attr_rows.itertuples():
        assert r.weight == 1.0, r                                    # P(C | m) = 1

    cc_rows = edges[edges["kind"] == "concept->concept"]
    assert len(cc_rows) == sum(len(s.sub_concepts) for s in net.specs)
    for r in cc_rows.itertuples():
        child, parent = spec_of[r.target], spec_of[r.source]
        ratio = extent_of[child.concept_index] / extent_of[parent.concept_index]
        assert np.isclose(r.weight, ratio), r                        # README ratio |Aj|/|Ai|

    weights = net.class_weights()                                    # (K, N)
    for s in net.specs:
        for k in range(net.n_classes):
            assert np.isclose(weights[k, s.flat_index],
                              lat[s.concept_index].purity(k)), s     # purity_k(C)


def test_concept_budget_capped_at_30():
    """The README budget N <= 30 must be enforced, not silently ignored."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.random((40, 6)) < 0.4,
                     columns=[f"a{i}" for i in range(6)]).astype(bool)
    y = pd.Series(rng.integers(0, 2, len(X)))
    lat = compute_disjunctive_lattice(X, y, max_intent_size=2, min_extent_size=1)
    try:
        select_top_concepts(lat, metric="f1", top_n=31)
    except ValueError:
        return
    raise AssertionError("select_top_concepts accepted N > 30")


def test_metrics_are_the_readme_ones():
    m = compute_metrics([1, 0, 1, 0], [1, 1, 1, 0], [0.9, 0.8, 0.7, 0.2])
    assert np.isclose(m["precision"], 2 / 3)      # TP=2, FP=1
    assert np.isclose(m["recall"], 1.0)           # FN=0
    assert np.isclose(m["f1"], 2 * (2 / 3) / (2 / 3 + 1))
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]


def test_nested_cv_keeps_outer_folds_for_evaluation():
    """Nested selection returns one outer-test score per model and fold."""
    rng = np.random.default_rng(23)
    n = 120
    target = np.tile([0, 1], n // 2)
    frame = pd.DataFrame({
        "signal": target + rng.normal(0, 0.4, n),
        "noise": rng.normal(0, 1, n),
        "target": target,
    })
    dataset = Dataset(
        name="synthetic", display_name="Synthetic", df=frame,
        target="target", positive_label=1, negative_label=0,
        positive_name="positive", negative_name="negative",
    )
    cfg = NFCAConfig(
        dataset="synthetic", n_bins=2, max_intent_size=2,
        min_extent_size=1, top_n=4, n_epochs=2, random_state=23,
    )
    with patch("src.train_eval.get_dataset", return_value=dataset):
        result = nested_cross_validate(
            cfg, outer_splits=2, inner_splits=2,
            candidates=[("small", {"top_n": 4})],
        )

    assert len(result["folds"]) == 2 * 3
    assert set(result["folds"]["model"]) == {
        "NeuralFCA (nested-selected)",
        "LogReg (binarized)",
        "RandomForest (binarized)",
    }
    assert result["folds"]["fold"].nunique() == 2
    assert result["folds"]["f1"].between(0, 1).all()
    assert result["selection"].query("selected")["model"].tolist() == [
        "small", "small",
    ]


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
            except Exception as exc:  # noqa: BLE001 - report and continue
                failures += 1
                print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    print("all self-checks passed" if not failures else f"{failures} check(s) failed")
    sys.exit(1 if failures else 0)
