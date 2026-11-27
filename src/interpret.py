"""
Interpretability tooling (README 'Interpretability Analysis'):

1. **Concept cards** — intent, extent, purity and trained output weights of
   the most important concept neurons, written in domain language.
2. **Activation paths** — per-object trace: present attributes -> fired
   concepts -> attention (gated head only) -> class probabilities ->
   a natural-language sentence.
3. **Comparison with standard interpretable models** — decision-tree rules and
   logistic-regression coefficients vs concept neurons.

A concept neuron *fires* for an object when its intent shares at least one
attribute with that object (the disjunctive semantics of the monotone Galois
connection).  This structural definition is what the explanations use: the
numeric sigmoid activations of hidden layers 2+ do not threshold at the extent
boundary, so "activation > 0.5" is *not* membership.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.tree import _tree

from .network_builder import ConceptNetwork

EXPL_DIR = Path("outputs/explanations")


# --------------------------------------------------------------------------- #
# Concept cards                                                                #
# --------------------------------------------------------------------------- #
def concept_card(net: ConceptNetwork, lattice, spec_position: int) -> Dict:
    """Full card for one concept neuron (position in ``net.specs``)."""
    spec = net.specs[spec_position]
    con = lattice[spec.concept_index]
    weights = net.class_weights()                       # (n_classes, n_concepts), trained
    return {
        "concept": spec.name,
        "flat_index": spec.flat_index,
        "level": spec.level,
        "intent": sorted(spec.intent),
        "intent_readable": " OR ".join(sorted(spec.intent)),
        "new_attributes": spec.label,
        "extent_size": int(con.extent_size),
        "purity_positive": float(con.purity()),
        "support_positive": float(con.recall()),
        "precision": float(con.precision),
        "recall": float(con.recall()),
        "f1": float(con.f1()),
        "stability": None if np.isnan(con.stability) else float(con.stability),
        "sub_concepts": [net.specs[s].name for s in spec.sub_concepts],
        "weights_to_classes": {str(lab): float(weights[k, spec.flat_index])
                               for k, lab in enumerate(net.class_labels)},
    }


def rank_concepts(net: ConceptNetwork, lattice, top: int = 5) -> List[Dict]:
    """Top-`top` concept neurons by |trained weight| to the positive class."""
    weights = net.class_weights()
    pos = net.positive_class
    order = sorted(net.specs, key=lambda s: abs(float(weights[pos, s.flat_index])),
                   reverse=True)
    return [concept_card(net, lattice, s.flat_index) for s in order[:top]]


def concept_card_text(card: Dict) -> str:
    """Human-readable concept card."""
    weights = "  ".join(f"{lab}: {v:+.2f}" for lab, v in card["weights_to_classes"].items())
    return (
        f"{card['concept']} (level {card['level']}): [{card['intent_readable']}]\n"
        f"  extent: {card['extent_size']} objects; purity(positive) = {card['purity_positive']:.2f}; "
        f"precision = {card['precision']:.2f}, recall = {card['recall']:.2f}, F1 = {card['f1']:.2f}\n"
        f"  trained weights to classes: {weights}"
    )


# --------------------------------------------------------------------------- #
# Per-object activation paths                                                  #
# --------------------------------------------------------------------------- #
def activation_path(
    net: ConceptNetwork,
    lattice,
    x_row: pd.Series,
    y_true: Optional[int] = None,
    top_k: int = 5,
) -> Dict:
    """Trace one object through the network (README item 3).

    Steps: present attributes -> fired concepts (disjunctive semantics) ->
    each neuron's signed contribution to the predicted class (trained weight
    x activation, times attention for the gated head) -> class probabilities
    -> natural-language sentence.  The prediction follows the network's own
    decision rule, including a tuned decision threshold.
    """
    row = x_row.reindex(list(net.attributes)).fillna(0.0)
    x_df = pd.DataFrame([row])
    attrs_present = sorted(str(a) for a in x_row.index[x_row.astype(bool)])
    present = set(attrs_present)

    out = net.explain(x_df)
    acts = np.asarray(out["activations"])[0]
    proba = np.asarray(out["proba"])[0]
    attn = np.asarray(out["attention"])[0] if net.attention_head else None
    weights = net.class_weights()                      # (n_classes, n_concepts), trained
    predicted = str(np.asarray(net.predict(x_df))[0])
    pred = list(net.class_labels).index(predicted)

    concepts = []
    for s in net.specs:
        if not (s.intent & present):
            continue
        gate = float(attn[s.flat_index]) if attn is not None else 1.0
        entry = {
            "concept": s.name,
            "label": s.label,
            "intent": " OR ".join(sorted(s.intent)),
            "level": s.level,
            "activation": float(acts[s.flat_index]),
            "purity_positive": float(lattice[s.concept_index].purity()),
            "weights_to_classes": {str(lab): float(weights[k, s.flat_index])
                                   for k, lab in enumerate(net.class_labels)},
        }
        if attn is not None:
            entry["attention"] = gate
        # signed contribution of the neuron to the logit of the predicted class
        entry["contribution"] = float(acts[s.flat_index] * gate * weights[pred, s.flat_index])
        concepts.append(entry)
    concepts.sort(key=lambda d: d["contribution"], reverse=True)

    # only neurons that push *towards* the predicted class are called drivers
    drivers = [c for c in concepts[:top_k] if c["contribution"] > 0][:3]
    n_fired = len(concepts)
    if drivers:
        support = ", ".join(f"'{c['intent']}' ({c['contribution']:+.2f})" for c in drivers)
        middle = (f"It activates {n_fired} of {len(net.specs)} concept neurons; the strongest "
                  f"support for class '{predicted}' comes from {support}.")
    elif n_fired:
        middle = (f"It activates {n_fired} of {len(net.specs)} concept neurons, none of which "
                  f"supports class '{predicted}'; the prediction rests on the remaining neurons.")
    else:
        middle = "It activates none of the selected concept neurons."
    probabilities = ", ".join(f"{lab} = {p:.2f}" for lab, p in zip(net.class_labels, proba))
    if net.decision_threshold_ is not None:
        rule = (f"its positive-class probability {proba[net.positive_class]:.2f} compared with "
                f"the tuned threshold {net.decision_threshold_:.2f}")
    else:
        rule = "the largest class probability"
    sentence = (
        f"The object has {', '.join(attrs_present) or 'no active attributes'}. "
        f"{middle} Class probabilities: {probabilities}; by {rule} the network predicts "
        f"'{predicted}'"
        + (f" (true: '{net.class_values[int(y_true)]}')" if y_true is not None else "") + "."
    )
    return {
        "attributes_present": attrs_present,
        "n_concepts_fired": n_fired,
        "concepts": concepts,
        "class_probabilities": {str(lab): float(p) for lab, p in zip(net.class_labels, proba)},
        "decision_threshold": net.decision_threshold_,
        "predicted": predicted,
        "sentence": sentence,
    }


def save_explanation(text: str, name: str, out_dir: str | Path = EXPL_DIR) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Comparison with standard interpretable models                                #
# --------------------------------------------------------------------------- #
def tree_rules(tree, feature_names: Sequence[str]) -> List[str]:
    """Extract human-readable rules from a fitted sklearn DecisionTree.

    ``tree_.value`` stores class *proportions* in current scikit-learn, so the
    leaf sample count comes from ``tree_.n_node_samples`` and the winning
    class share from ``value``."""
    tree_ = tree.tree_
    rules: List[str] = []

    def recurse(node: int, conditions: List[str]):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_names[tree_.feature[node]]
            thr = tree_.threshold[node]
            recurse(tree_.children_left[node], conditions + [f"{name} <= {thr:.2f}"])
            recurse(tree_.children_right[node], conditions + [f"{name} > {thr:.2f}"])
        else:
            value = tree_.value[node][0]
            pred = int(np.argmax(value))
            rules.append("IF " + " AND ".join(conditions) + f" THEN class={pred} "
                         f"(n={int(tree_.n_node_samples[node])}, "
                         f"purity={float(value[pred]):.2f})")

    recurse(0, [])
    return rules


def logistic_top_features(lr_pipeline, feature_names: Sequence[str],
                          top: int = 10) -> pd.DataFrame:
    """|coefficient|-ranked logistic-regression features (interpretable)."""
    clf = lr_pipeline.named_steps["clf"] if hasattr(lr_pipeline, "named_steps") else lr_pipeline
    coefs = clf.coef_[0]
    names = list(feature_names)
    df = pd.DataFrame({"feature": names, "coefficient": coefs,
                       "abs": np.abs(coefs)}).sort_values("abs", ascending=False)
    return df.head(top).drop(columns="abs").reset_index(drop=True)


def interpretability_comparison(
    nfca_net: ConceptNetwork,
    nfca_lattice,
    tree_pipeline,
    lr_pipeline,
    raw_feature_names: Sequence[str],
) -> Dict:
    """Side-by-side interpretability accounting (README item 6)."""
    names = list(raw_feature_names)
    rules = tree_rules(tree_pipeline.named_steps["clf"], names)
    lr_top = logistic_top_features(lr_pipeline, names)
    n_concepts = len(nfca_net.specs)
    avg_intent = float(np.mean([len(s.intent) for s in nfca_net.specs]))
    return {
        "neural_fca": {
            "units": n_concepts,
            "avg_intent_size": avg_intent,
            "units_are": "disjunctive concepts (intent = readable attribute set, "
                         "extent = the objects whose attributes fire the neuron)",
            "per_object_explanation": "activation path: fired concepts + trained "
                                      "conditional-probability weights (+ attention)",
            "global_structure": "concept lattice (covering relation, levels)",
        },
        "decision_tree": {
            "units": len(rules),
            "units_are": "conjunctive rules (paths root->leaf)",
            "example_rules": rules[:5],
        },
        "logistic_regression": {
            "units": len(names),
            "units_are": "linear feature weights",
            "top_features": lr_top.to_dict(orient="records"),
        },
    }


# --------------------------------------------------------------------------- #
# Coverage of the training set by selected concepts                            #
# --------------------------------------------------------------------------- #
def concept_coverage_stats(net: ConceptNetwork, lattice,
                           X_bin: Optional[pd.DataFrame] = None) -> Dict:
    """Architecture-level metrics (README): training-set coverage by the
    selected concepts — the *structural* definition (union of extents) — plus
    how many concept neurons fire per object on binarized data."""
    union = 0
    for s in net.specs:
        union |= lattice[s.concept_index].extent
    out: Dict[str, float] = {
        "coverage": union.bit_count() / lattice.n_objects,
        "n_uncovered": float(lattice.n_objects - union.bit_count()),
        "avg_extent_size": float(np.mean([s.extent_size for s in net.specs])),
    }
    if X_bin is not None:
        X = np.asarray(X_bin, dtype=bool)
        names = list(X_bin.columns)
        col_of = {name: i for i, name in enumerate(names)}
        per_object = np.zeros(len(X), dtype=int)
        for s in net.specs:
            mask = np.zeros(len(X), dtype=bool)
            for m in s.intent:
                mask |= X[:, col_of[m]]
            per_object += mask
        out["avg_concepts_per_object"] = float(per_object.mean())
    return out
