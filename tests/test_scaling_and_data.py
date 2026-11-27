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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import make_tabular_views, stratified_split  # noqa: E402
from src.context import compute_disjunctive_lattice  # noqa: E402
from src.network_builder import build_network  # noqa: E402
from src.concept_selection import select_top_concepts  # noqa: E402
from src.evaluation import compute_metrics  # noqa: E402
from src.scaling import make_binarizer  # noqa: E402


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
