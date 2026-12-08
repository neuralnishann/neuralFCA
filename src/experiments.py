"""
One-command reproduction of every experiment in the report.

    python -m src.experiments            # full suite (~ a few minutes)

Artifacts written:
    outputs/metrics/*.csv, outputs/metrics/experiments.json
    outputs/figures/*.png
    outputs/explanations/*.txt
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

# Import baselines before anything that pulls in torch (network_builder /
# train_eval / interpret): xgboost must be imported before torch to stay in
# process; baselines.py falls back to an isolated subprocess otherwise.
from .baselines import run_baselines
from .interpret import (
    activation_path,
    concept_card_text,
    concept_coverage_stats,
    interpretability_comparison,
    rank_concepts,
    save_explanation,
)
from .train_eval import (
    NFCAConfig,
    ablation_gating,
    choose_n_on_validation,
    run_pipeline,
    run_secondary_dataset,
    select_best_on_validation,
    stability_across_splits,
    sweep_activations,
    sweep_binarization,
    sweep_binarization_grid,
    sweep_epochs,
    sweep_improvements,
    sweep_initialization,
    sweep_n_concepts,
    sweep_selection_metrics,
    sweep_selection_strategy,
)
from . import viz
from .context import benchmark_lattice_algorithms, compute_disjunctive_lattice
from .concept_selection import select_top_concepts
from .evaluation import aggregate_runs
from .network_builder import build_network
from .scaling import attribute_target_table
from .train_eval import evaluate_nfca_on_bins

METRICS_DIR = Path("outputs/metrics")


def _save(df: pd.DataFrame, name: str) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_DIR / f"{name}.csv", index=False)
    print(f"  saved outputs/metrics/{name}.csv")


# --------------------------------------------------------------------------- #
def main(data_dir: str = "data/raw") -> Dict:
    t_start = time.perf_counter()
    results: Dict = {}
    base_cfg = NFCAConfig()

    # ------------------------------------------------------------------ #
    print("== E0: predeclared main configuration (primary dataset) ==")
    main_out = run_pipeline(base_cfg, data_dir)
    results["main"] = {
        "row": main_out["row"],
        "lattice": {
            "algorithm": main_out["lattice"].algorithm,
            "build_time_s": main_out["lattice"].build_time_s,
            "n_candidates": main_out["lattice"].n_candidates,
            "n_concepts_kept": len(main_out["lattice"]),
            "n_selected": len(main_out["selected"]),
            "coverage": main_out["coverage"]["coverage"],
            "avg_extent": main_out["coverage"]["avg_extent_size"],
        },
        "network": {
            "n_params": main_out["network"].n_parameters,
            "n_connections": main_out["network"].n_connections,
            "n_levels": main_out["network"].n_levels,
            "level_sizes": main_out["network"].level_sizes,
            "train_time_s": main_out["network"].train_time_s,
            "n_epochs": main_out["network"].n_epochs_run,
        },
        "metrics": {k: v for k, v in main_out["metrics"].items() if k != "confusion_matrix"},
    }
    data = main_out["data"]

    # lattice algorithm cross-validation (direct enumerator vs exact CbO)
    from .context import cross_validate_direct
    results["lattice_validation"] = cross_validate_direct(
        data.X_train_bin, data.y_train, max_intent_size=base_cfg.max_intent_size)
    print(f"  lattice check: {results['lattice_validation']}")

    # lattice algorithm benchmark (README: 'the choice of lattice algorithm
    # matters' — direct k-level enumeration vs FCApy Sofia / CbO)
    print("== E0b: lattice algorithm benchmark ==")
    results["lattice_benchmark"] = benchmark_lattice_algorithms(
        data.X_train_bin, data.y_train, max_intent_size=base_cfg.max_intent_size)
    _save(results["lattice_benchmark"], "lattice_benchmark")

    # save the processed splits (binarized contexts) for reuse / inspection
    proc = Path("data/processed")
    proc.mkdir(parents=True, exist_ok=True)
    data.X_train_bin.to_csv(proc / "pima_X_train_bin.csv", index=False)
    data.X_test_bin.to_csv(proc / "pima_X_test_bin.csv", index=False)
    data.y_train.to_frame().to_csv(proc / "pima_y_train.csv", index=False)
    data.y_test.to_frame().to_csv(proc / "pima_y_test.csv", index=False)

    # the binarization record + attribute/target justification the README asks
    # the report to state ('per-feature binning strategy', 'correlation with target')
    _save(data.binarizer.spec.to_frame(data.binarizer.attributes_per_feature_),
          "binarization_spec")
    _save(attribute_target_table(data.X_train_bin, data.y_train),
          "attribute_target_table")

    base_tbl = run_baselines(data.X_train, data.y_train, data.X_test,
                             data.y_test, random_state=base_cfg.random_state,
                             categorical_columns=data.ds.categorical_columns)["table"]
    main_table = pd.concat(
        [base_tbl, pd.DataFrame([{k: v for k, v in main_out["row"].items()
                                  if k in base_tbl.columns}])],
        ignore_index=True,
    )
    _save(main_table, "main_comparison")

    # ------------------------------------------------------------------ #
    print("== E1: binarization strategies ==")
    results["binarization"] = sweep_binarization(base_cfg, data_dir=data_dir)
    _save(results["binarization"], "sweep_binarization")

    print("== E1b: binarization grid (strategy x bins) ==")
    results["binarization_grid"] = sweep_binarization_grid(base_cfg, data_dir=data_dir)
    _save(results["binarization_grid"], "sweep_binarization_grid")

    print("== E2: selection metrics ==")
    results["selection"] = sweep_selection_metrics(base_cfg, data_dir=data_dir)
    _save(results["selection"], "sweep_selection_metrics")

    print("== E2b: selection strategy (topn vs diverse) ==")
    results["selection_strategy"] = sweep_selection_strategy(base_cfg, data_dir=data_dir)
    _save(results["selection_strategy"], "sweep_selection_strategy")

    print("== E3: activation functions ==")
    results["activation"] = sweep_activations(base_cfg, data_dir=data_dir)
    _save(results["activation"], "sweep_activations")

    print("== E4: weight initialization ==")
    results["init"] = sweep_initialization(base_cfg, data_dir=data_dir)
    _save(results["init"], "sweep_initialization")

    print("== E5: concept budget N ==")
    results["n_concepts"] = sweep_n_concepts(base_cfg, data_dir=data_dir)
    _save(results["n_concepts"], "sweep_n_concepts")

    print("== E5b: training length (epochs) ==")
    results["epochs"] = sweep_epochs(replace(base_cfg, n_epochs=2000), data_dir=data_dir)
    _save(results["epochs"], "sweep_epochs")

    print("== E5c: choose N on a validation split ==")
    val_n = choose_n_on_validation(base_cfg, data_dir=data_dir)
    results["validation_n"] = {"curve": val_n["curve"].to_dict(orient="records"),
                               "best_n": val_n["best_n"], "row": val_n["row"]}
    _save(val_n["curve"], "validation_n_curve")
    viz.plot_validation_curve(val_n["curve"], "outputs/figures/e5c_validation_curve.png")

    print("== E6: stability across 3 splits (baselines + Neural FCA) ==")
    results["splits"] = stability_across_splits(base_cfg, data_dir=data_dir)
    _save(results["splits"], "stability_splits")
    _save(aggregate_runs([results["splits"]]), "stability_summary")

    print("== E7: gating ablation ==")
    results["gating"] = ablation_gating(base_cfg, data_dir=data_dir)
    _save(results["gating"], "ablation_gating")

    print("== E8: second dataset (breast cancer) ==")
    ds2 = run_secondary_dataset(base_cfg, data_dir=data_dir)
    results["dataset2"] = {
        "table": ds2["table"].to_dict(orient="records"),
        "metrics": {k: v for k, v in ds2["metrics"].items() if k != "confusion_matrix"},
        "coverage": ds2["coverage"],
        "n_attributes": ds2["data"].n_attributes,
        "n_concepts_kept": len(ds2["lattice"]),
        "n_selected": len(ds2["selected"]),
    }
    _save(ds2["table"], "dataset2_comparison")

    print("== E8b: mixed-type dataset (Titanic) ==")
    mixed = run_secondary_dataset(base_cfg, data_dir=data_dir,
                                  dataset="titanic", n_bins=3)
    results["mixed_dataset"] = {
        "table": mixed["table"].to_dict(orient="records"),
        "metrics": {k: v for k, v in mixed["metrics"].items()
                    if k != "confusion_matrix"},
        "coverage": mixed["coverage"],
        "n_attributes": mixed["data"].n_attributes,
        "n_concepts_kept": len(mixed["lattice"]),
        "n_selected": len(mixed["selected"]),
        "decision_threshold": mixed["network"].decision_threshold_,
    }
    _save(mixed["table"], "titanic_comparison")

    print("== E10: improvement levers (two-sided selection, balanced loss, "
          "threshold tuning, k=4, diverse, ensemble) ==")
    results["improvements"] = sweep_improvements(base_cfg, data_dir=data_dir)
    _save(results["improvements"], "sweep_improvements")
    imp_plot = results["improvements"].assign(
        variant=lambda d: d["variant"].str.slice(0, 26))
    viz.plot_sweep_bars(imp_plot, x="variant", y="f1",
                        title="Improvement levers (fixed split)",
                        path="outputs/figures/e10_improvements.png")

    print("== E11: validation-only model selection (no test scoring in E11) ==")
    val_sel = select_best_on_validation(base_cfg, data_dir=data_dir)
    results["validation_selection"] = {
        "table": val_sel["table"].to_dict(orient="records"),
        "best": val_sel["best_tag"],
        "final_row": val_sel["final_row"],
    }
    _save(val_sel["table"], "validation_selection")
    _save(pd.DataFrame([val_sel["final_row"]]), "validation_selection_final")

    # ------------------------------------------------------------------ #
    print("== E9: interpretability artifacts ==")
    net = main_out["network"]
    lattice = main_out["lattice"]

    # top concept cards
    cards = rank_concepts(net, lattice, top=5)
    results["top_concepts"] = cards
    cards_text = "\n\n".join(concept_card_text(c) for c in cards)
    save_explanation(cards_text, "top_concept_cards")

    # activation paths for two test objects (one per class, correctly classified)
    X_test_bin = data.X_test_bin
    y_test = data.y_test
    y_arr = y_test.to_numpy()
    preds = np.asarray(net.predict(X_test_bin))

    def _first_correct(label: int) -> int:
        """First test object of this class the model classifies correctly —
        explanations are demonstrated on correct predictions."""
        correct = np.flatnonzero((y_arr == label) & (preds == label))
        fallback = np.flatnonzero(y_arr == label)
        return int(correct[0] if len(correct) else fallback[0])

    explanations = []
    for tag, idx in (("positive_object", _first_correct(1)),
                     ("negative_object", _first_correct(0))):
        path_exp = activation_path(net, lattice, X_test_bin.iloc[idx],
                                   y_true=int(y_test.iloc[idx]))
        save_explanation(json.dumps(path_exp, indent=2), f"activation_path_{tag}")
        explanations.append(path_exp)
        print(f"  [{tag}] {path_exp['sentence']}")
    results["activation_paths"] = explanations

    # interpretability comparison vs DT / LR
    base_models = run_baselines(data.X_train, data.y_train, data.X_test,
                                data.y_test, random_state=base_cfg.random_state,
                                categorical_columns=data.ds.categorical_columns,
                                return_models=True)["models"]
    interp = interpretability_comparison(
        net, lattice, base_models["DecisionTree"], base_models["LogReg"],
        data.X_train.columns,
    )
    results["interpretability_comparison"] = interp
    save_explanation(json.dumps(interp, indent=2), "interpretability_comparison")

    # coverage stats
    results["coverage_stats"] = concept_coverage_stats(net, lattice, data.X_train_bin)

    # ------------------------------------------------------------------ #
    print("== figures ==")
    figs: Dict[str, str] = {}
    df_raw = data.ds.df
    viz.plot_class_balance(df_raw, data.ds.target, "outputs/figures/class_balance.png")
    viz.plot_feature_distributions(df_raw, list(data.X_train.columns),
                                   data.ds.target, path="outputs/figures/distributions.png")
    viz.plot_missingness(df_raw, "outputs/figures/missingness.png")
    viz.plot_attribute_prevalence(data.X_train_bin,
                                  "outputs/figures/attribute_prevalence.png")
    viz.draw_lattice(lattice, main_out["selected"],
                     "outputs/lattices/k_level_diagram.png")
    viz.draw_network(net, "outputs/figures/concept_network.png")
    viz.plot_confusion_matrix(main_out["metrics"]["confusion_matrix"],
                              [str(data.ds.negative_label), str(data.ds.positive_label)],
                              "Neural FCA confusion matrix",
                              "outputs/figures/confusion_matrix_nfca.png")
    viz.plot_loss_curves({"NeuralFCA": main_out["history"]},
                         "outputs/figures/loss_curve.png")
    viz.plot_sweep_bars(results["binarization"], x="strategy",
                        title="Binarization strategies", path="outputs/figures/e1_binarization.png")
    viz.plot_sweep_bars(results["selection"], x="metric", y="f1",
                        title="Selection metrics", path="outputs/figures/e2_selection.png")
    viz.plot_sweep_bars(results["activation"], x="activation",
                        title="Activation functions", path="outputs/figures/e3_activations.png")
    viz.plot_sweep_bars(results["init"], x="init",
                        title="Weight initialization", path="outputs/figures/e4_init.png")
    viz.plot_n_sweep(results["n_concepts"], "outputs/figures/e5_n_concepts.png")
    viz.plot_sweep_bars(results["gating"], x="init", y="f1", hue="gated",
                        title="Gated attention head ablation",
                        path="outputs/figures/e7_gating.png")
    print("  figures saved under outputs/figures/ and outputs/lattices/")

    # ------------------------------------------------------------------ #
    # every 'fixed parameter' the README protocol asks to report, in one file
    print("== protocol summary ==")
    net_arch = net.architecture()
    results["protocol"] = {
        "dataset": {"name": data.ds.display_name,
                    "n_rows": int(data.ds.df.shape[0]),
                    "n_features_raw": len(data.X_train.columns),
                    "target": data.ds.target},
        "binarization": {"strategy": base_cfg.binarization, "n_bins": base_cfg.n_bins,
                         "n_attributes": data.n_attributes,
                         "per_feature": data.binarizer.spec
                         .to_frame(data.binarizer.attributes_per_feature_)
                         .to_dict(orient="records")},
        "lattice": {"algorithm": lattice.algorithm,
                    "k_max_intent_size": base_cfg.max_intent_size,
                    "min_extent_size": base_cfg.min_extent_size,
                    "n_concepts_kept": len(lattice),
                    "level_sizes_full_k_diagram": {str(k): int(v)
                                                   for k, v in lattice.level_sizes().items()}},
        "selection": {"metric": base_cfg.selection_metric, "alpha": base_cfg.alpha,
                      "top_n_budget": base_cfg.top_n,
                      "n_selected": len(main_out["selected"]),
                      "coverage": main_out["coverage"]["coverage"],
                      "avg_extent": main_out["coverage"]["avg_extent_size"],
                      "configuration": "predeclared F1 selection, N=30"},
        "network": {**net_arch,
                    "level_sizes_before_selection": {str(k): int(v)
                                                     for k, v in lattice.level_sizes().items()},
                    "level_sizes_after_selection": {str(i + 1): int(v) for i, v
                                                    in enumerate(net_arch["neurons_per_layer"])},
                    "optimizer": "Adam", "lr": base_cfg.lr,
                    "n_epochs": base_cfg.n_epochs, "loss": "CrossEntropyLoss",
                    "decision_threshold": net.decision_threshold_,
                    "train_time_s": net.train_time_s,
                    "train_time_per_epoch_s": net.train_time_per_epoch},
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "protocol_summary.json").write_text(
        json.dumps(_to_jsonable(results["protocol"]), indent=2))
    print("  saved outputs/metrics/protocol_summary.json")

    # ------------------------------------------------------------------ #
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in results.items()
                    if k not in {"splits"}}
    (METRICS_DIR / "experiments.json").write_text(
        json.dumps(_to_jsonable(serializable), indent=2, default=str))
    results["splits"].to_csv(METRICS_DIR / "stability_splits.csv", index=False)

    print(f"done in {time.perf_counter() - t_start:.1f}s")
    return results


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (pd.DataFrame,)):
        return obj.to_dict(orient="records")
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


if __name__ == "__main__":
    main()
