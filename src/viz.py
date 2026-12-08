"""
Publication-quality figures for EDA, lattices, networks, and ablations.

Every function saves its figure (default directory ``outputs/figures``) and
returns the saved path; the matplotlib figure is left *open* so notebooks can
display it with ``plt.show()``.  The Agg backend is only forced for headless
Linux scripts — Jupyter keeps its own (inline) backend.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import matplotlib
if (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
        and "inline" not in matplotlib.get_backend().lower()):
    matplotlib.use("Agg")       # headless scripts; notebooks keep their backend
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from textwrap import fill

FIG_DIR = Path("outputs/figures")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _ensure(path: Optional[str]) -> Path:
    if path is None:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        return FIG_DIR / "figure.png"
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _draw_labels(ax, pos: Dict, label_of: Dict, level_of: Dict, font_size: float = 6):
    """Node labels that stay readable on dense levels: long names are wrapped
    and, when a level holds more than 8 nodes, labels alternate above/below
    the node so neighbours do not collide."""
    by_level: Dict[int, List] = {}
    for node, lv in level_of.items():
        by_level.setdefault(lv, []).append(node)
    for nodes in by_level.values():
        dense = len(nodes) > 8
        nodes.sort(key=lambda nd: pos[nd][0])
        for k, node in enumerate(nodes):
            x, y = pos[node]
            dy = (0.34 if k % 2 == 0 else -0.34) if dense else 0.0
            ax.text(x, y + dy, fill(label_of[node], width=18),
                    ha="center", va="center" if dy == 0 else ("bottom" if dy > 0 else "top"),
                    fontsize=font_size - (0.5 if dense else 0.0), linespacing=0.95)


def save(fig, path: Optional[str] = None, dpi: int = 160) -> Path:
    """Save ``fig`` (creating parent folders) and return the path.  The figure
    stays open for notebooks / further edits; close it explicitly in long
    scripts if memory matters."""
    out = _ensure(path)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


# --------------------------------------------------------------------------- #
# EDA                                                                          #
# --------------------------------------------------------------------------- #
def plot_class_balance(df: pd.DataFrame, target: str, path: Optional[str] = None):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    counts = df[target].value_counts().sort_index()
    axes[0].bar(counts.index.astype(str), counts.values, color=["#4c72b0", "#c44e52"])
    axes[0].set_title("Class counts")
    axes[1].pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%",
                colors=["#4c72b0", "#c44e52"])
    axes[1].set_title("Class share")
    return save(fig, path)


def plot_feature_distributions(df: pd.DataFrame, features: Sequence[str],
                               target: str, n_cols: int = 4,
                               path: Optional[str] = None):
    """Histograms per feature split by class — justifies the binning cuts."""
    n = len(features)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, features):
        for cls, sub in df.groupby(target):
            ax.hist(sub[col].dropna(), bins=30, alpha=0.55, label=f"class {cls}")
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=8)
    return save(fig, path)


def plot_missingness(df: pd.DataFrame, path: Optional[str] = None):
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3))
    if len(miss):
        ax.barh(miss.index, miss.values, color="#c44e52")
        ax.set_xlabel("# missing (impossible zeros)")
    else:
        ax.text(0.5, 0.5, "no missing values", ha="center")
    return save(fig, path)


def plot_attribute_prevalence(X_bin: pd.DataFrame, path: Optional[str] = None):
    """Share of objects having each binary attribute — checks for empty or
    saturated attributes (README 'Typical Mistakes')."""
    prev = X_bin.mean().sort_values()
    fig, ax = plt.subplots(figsize=(6, max(3, 0.18 * len(prev))))
    ax.barh(prev.index, prev.values, color="#55a868")
    ax.axvline(0.02, color="red", ls="--", lw=0.8)
    ax.axvline(0.98, color="red", ls="--", lw=0.8)
    ax.set_xlabel("prevalence (share of objects with attribute = 1)")
    ax.tick_params(labelsize=7)
    return save(fig, path)


# --------------------------------------------------------------------------- #
# Lattice / network diagrams                                                   #
# --------------------------------------------------------------------------- #
def draw_lattice(lattice, selected: Sequence[int], path: Optional[str] = None,
                 title: str = "Disjunctive concept lattice (k-level diagram)",
                 max_nodes: int = 40, figsize=(14, 8)):
    """Lattice diagram of the k-level diagram: nodes = concepts (labelled with
    the attributes that are new w.r.t. their covering parents), edges =
    covering relation; selected concepts are highlighted."""
    # Cap the drawing to the strongest concepts (by F1) + always keep selected
    order = sorted(range(len(lattice)),
                   key=lambda i: (-lattice[i].f1(), lattice[i].extent_size))
    keep = set(order[:max_nodes]) | {int(i) for i in selected}
    keep_idx = sorted(keep)
    remap = {old: new for new, old in enumerate(keep_idx)}
    intents = [lattice[i].intent for i in keep_idx]
    sel_new = {remap[int(i)] for i in selected if int(i) in remap}

    # covering restricted to the drawn subset
    n = len(intents)
    sub = [[j for j in range(n) if j != i and intents[j] < intents[i]]
           for i in range(n)]
    edges = []
    for i in range(n):
        for j in sub[i]:
            if not any(intents[j] < intents[k] < intents[i] for k in sub[i]):
                edges.append((j, i))
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)

    levels: Dict[int, List[int]] = {}
    for i, intent in enumerate(intents):
        levels.setdefault(len(intent), []).append(i)
    pos = {}
    for lvl, nodes in levels.items():
        for k, node in enumerate(sorted(nodes)):
            pos[node] = (lvl + (k - (len(nodes) - 1) / 2) * 0.45 / max(1, len(levels)),
                         -lvl)

    node_colors = ["#f5b942" if i in sel_new else "#cccccc" for i in G.nodes]
    labels = {}
    for i in G.nodes:
        parent_intents = [intents[j] for j, _ in edges if _ == i]
        new = (set(intents[i]) - set().union(*parent_intents)) if parent_intents else set(intents[i])
        labels[i] = ", ".join(sorted(new)) if new else "•"

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999999", width=1.0,
                           arrows=False, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=420, edgecolors="#555555", linewidths=0.6)
    _draw_labels(ax, pos, labels, {i: len(intent) for i, intent in enumerate(intents)})
    ax.set_title(title + f"  (showing {n} of {len(lattice)} concepts)",
                 loc="left")
    ax.axis("off")
    return save(fig, path)


def draw_network(net, path: Optional[str] = None,
                 title: str = "Neural FCA concept network",
                 highlighted: Optional[Set[int]] = None,
                 with_edge_weights: bool = True, figsize=(15, 8)):
    """The trained concept network: nodes = attribute / concept / class
    neurons grouped by level, edges colored by signed weight (red = positive,
    blue = negative; intensity = magnitude).  Edge numbers are printed for the
    concept->concept and concept->class edges."""
    G = nx.DiGraph()
    label_of: Dict[tuple, str] = {}
    level_of: Dict[tuple, int] = {}

    for a_i, attr in enumerate(net.attributes):
        node = ("attr", a_i)
        G.add_node(node)
        label_of[node] = attr
        level_of[node] = 0
    for s in net.specs:
        node = ("con", s.flat_index)
        G.add_node(node)
        label_of[node] = s.label or s.name
        level_of[node] = s.level
    for k, lab in enumerate(net.class_labels):
        node = ("cls", k)
        G.add_node(node)
        label_of[node] = f"y={lab}"
        level_of[node] = net.n_levels + 1

    flat_of = {s.name: s.flat_index for s in net.specs}
    class_index = {str(lab): k for k, lab in enumerate(net.class_labels)}
    for edge in net.edge_table().itertuples():
        if edge.kind == "attribute->concept":
            src, dst = ("attr", net.attr_index[edge.source]), ("con", flat_of[edge.target])
        elif edge.kind == "concept->concept":
            src, dst = ("con", flat_of[edge.source]), ("con", flat_of[edge.target])
        else:
            src, dst = ("con", flat_of[edge.source]), ("cls", class_index[edge.target])
        G.add_edge(src, dst, weight=float(edge.weight))

    # layout: x by (level, position), y = -level
    pos = {}
    levels: Dict[int, List[tuple]] = {}
    for node, lv in level_of.items():
        levels.setdefault(lv, []).append(node)
    for lv, nodes in levels.items():
        nodes_sorted = sorted(nodes, key=lambda nd: label_of[nd])
        for k, node in enumerate(nodes_sorted):
            pos[node] = (k - (len(nodes_sorted) - 1) / 2, -lv)

    fig, ax = plt.subplots(figsize=figsize)
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    vmax = max((abs(w) for w in weights), default=1.0) or 1.0
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=weights,
                           edge_cmap=plt.cm.RdBu_r, edge_vmin=-vmax, edge_vmax=vmax,
                           width=1.6, arrows=True, arrowsize=8, alpha=0.85)
    hl = highlighted or set()
    node_colors = []
    for node in G.nodes:
        if node[0] == "attr":
            node_colors.append("#8da0cb")
        elif node[0] == "cls":
            node_colors.append("#e78ac3")
        elif node[1] in hl:
            node_colors.append("#f5b942")
        else:
            node_colors.append("#66c2a5")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=430,
                           edgecolors="#444444", linewidths=0.5)
    _draw_labels(ax, pos, label_of, level_of)
    if with_edge_weights:
        edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)
                       if u[0] != "attr" and abs(d["weight"]) > 0.05}
        nx.draw_networkx_edge_labels(G, pos, edge_labels, label_pos=0.55,
                                     ax=ax, font_size=5, rotate=False)
    ax.set_title(title, loc="left")
    ax.axis("off")
    return save(fig, path)


# --------------------------------------------------------------------------- #
# Experiment plots                                                             #
# --------------------------------------------------------------------------- #
def plot_validation_curve(curve: pd.DataFrame, path: Optional[str] = None):
    """Validation F1 (and train coverage) across the concept budget N — the
    'choose N on validation' curve (README 'Typical Mistakes')."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(curve["N"], curve["val_f1"], "o-", color="#4c72b0", label="validation F1")
    ax.plot(curve["N"], curve["coverage_train"], "s--", color="#c44e52", label="train coverage")
    best = curve.loc[curve["val_f1"].idxmax()]
    ax.axvline(best["N"], color="#55a868", ls="--", lw=1)
    ax.annotate(f"chosen N = {int(best['N'])}", (best["N"], best["val_f1"]),
                xytext=(6, -12), textcoords="offset points", color="#55a868", fontsize=9)
    ax.set_xlabel("N selected concepts")
    ax.set_ylabel("F1 / coverage")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.set_title("Choosing N on the validation split", loc="left")
    return save(fig, path)


def plot_sweep_bars(df: pd.DataFrame, x: str, y: str = "f1", hue: Optional[str] = None,
                    title: str = "", path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if hue:
        cats_x = list(df[x].unique())
        cats_h = list(df[hue].unique())
        width = 0.8 / len(cats_h)
        for i, h in enumerate(cats_h):
            sub = df[df[hue] == h].set_index(x)
            sub = sub.reindex(cats_x)
            ax.bar(np.arange(len(cats_x)) + i * width, sub[y], width, label=str(h))
        ax.set_xticks(np.arange(len(cats_x)) + width / 2)
        ax.set_xticklabels([str(c) for c in cats_x])
        ax.legend(title=hue)
    else:
        ax.bar(df[x].astype(str), df[y], color="#4c72b0")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title, loc="left")
    return save(fig, path)


def plot_n_sweep(df: pd.DataFrame, path: Optional[str] = None):
    """Quality vs interpretability proxies across the concept budget N."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    f1_col = "val_f1" if "val_f1" in df.columns else "f1"
    accuracy_col = "val_accuracy" if "val_accuracy" in df.columns else "accuracy"
    axes[0].plot(df["N"], df[f1_col], "o-", color="#4c72b0", label="F1")
    axes[0].plot(df["N"], df[accuracy_col], "s--", color="#55a868", label="accuracy")
    axes[0].set_xlabel("N selected concepts"); axes[0].legend(); axes[0].set_title("Quality")
    axes[1].plot(df["N"], df["coverage"], "o-", color="#c44e52")
    axes[1].set_xlabel("N"); axes[1].set_title("Train-set coverage")
    axes[2].plot(df["N"], df["avg_purity"], "o-", color="#8172b2", label="purity")
    axes[2].plot(df["N"], df["avg_intent_size"], "s--", color="#937860", label="intent size")
    axes[2].set_xlabel("N"); axes[2].legend(); axes[2].set_title("Interpretability proxies")
    return save(fig, path)


def plot_loss_curves(histories: Dict[str, Dict], path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, h in histories.items():
        ax.plot(h["epoch"], h["loss"], label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("CrossEntropy loss"); ax.legend()
    ax.set_title("Training curves", loc="left")
    return save(fig, path)


def plot_confusion_matrix(cm: List[List[int]], classes: Sequence[str],
                          title: str = "Confusion matrix",
                          path: Optional[str] = None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), [str(c) for c in classes], fontsize=8)
    ax.set_yticks(range(len(classes)), [str(c) for c in classes], fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return save(fig, path)
