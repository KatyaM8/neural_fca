"""Диаграмма понятий, взвешенная сеть и эффект числа понятий."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import pipeline as p


OUT = p.ROOT / "outputs"
BLUE = "#225E83"
ORANGE = "#B65039"


def plot_lattice():
    nodes = pd.read_csv(OUT / "lattice_nodes.csv")
    edges = pd.read_csv(OUT / "lattice_edges.csv")
    positions = {}
    figure, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    for level, group in nodes.groupby("level"):
        x = np.linspace(0, 1, len(group))
        for concept, coordinate in zip(group.concept_id, x):
            positions[concept] = (coordinate, level)
        axis.scatter(x, np.full(len(group), level), s=12 if level == 1 else 4,
                     color=BLUE, alpha=0.45, zorder=2)
    segments = [(positions[i], positions[j]) for i, j in edges.itertuples(index=False)]
    axis.add_collection(LineCollection(segments, colors=BLUE, alpha=0.09, linewidths=0.6))
    selected = set(nodes.loc[nodes.selected, "concept_id"])
    chosen_edges = [(positions[i], positions[j]) for i, j in edges.itertuples(index=False)
                    if i in selected and j in selected]
    axis.add_collection(LineCollection(chosen_edges, colors=ORANGE, linewidths=1.5))
    axis.scatter(*np.array([positions[i] for i in selected]).T, color=ORANGE, s=22, zorder=3,
                 label="10 выбранных понятий")
    axis.set(xlim=(-0.025, 1.025), ylim=(0.8, 3.2), xticks=[], yticks=[1, 2, 3],
             ylabel="Число признаков в интенте",
             title=f"k = 3 · {len(nodes)} непустых интентов · {len(edges)} рёбер покрытия")
    axis.legend(frameon=False, loc="lower center")
    figure.savefig(OUT / "lattice.png", dpi=170)
    plt.close(figure)


def plot_tertile_network():
    edges = pd.read_csv(OUT / "network_q3_weights.csv")
    cards = pd.read_csv(OUT / "concept_cards_q3.csv")
    inputs = sorted(set(edges.source) - set(cards.concept))
    groups = [inputs, cards.concept.tolist(), ["HoReCa", "Retail"]]
    figure, axis = plt.subplots(figsize=(12, 7.4), layout="constrained")
    positions = {}
    for col, group in enumerate(groups):
        y_values = np.linspace(0.94, 0.06, len(group)) if len(group) > 2 else [0.65, 0.35]
        for name, y in zip(group, y_values):
            positions[name] = (col, y)
            align = "right" if col == 0 else "left"
            offset = -0.035 if col == 0 else 0.035
            axis.text(col + offset, y, name.replace("_", " "), ha=align, va="center",
                      fontsize=9, zorder=2, bbox=dict(facecolor="white", edgecolor="none", pad=1))
            axis.scatter(col, y, color=BLUE, s=22, zorder=3)
    max_weight = edges.learned.abs().max()
    for edge in edges.itertuples(index=False):
        x, y = zip(positions[edge.source], positions[edge.target])
        strength = abs(edge.learned) / max_weight
        axis.plot(x, y, color=BLUE if edge.learned >= 0 else ORANGE,
                  alpha=0.15 + 0.75 * strength, linewidth=0.4 + 2 * strength)
    for col, title in enumerate(["Бинарные входы со связями", "Понятия", "Классы"]):
        axis.text(col, 1.01, title, fontsize=11, ha="center", fontweight="bold")
    axis.legend(handles=[Line2D([], [], color=BLUE, label="Положительный вес"),
                         Line2D([], [], color=ORANGE, label="Отрицательный вес")],
                loc="lower right", ncol=2, frameon=False)
    axis.set(xlim=(-0.63, 2.4), ylim=(-0.04, 1.05))
    axis.axis("off")
    figure.savefig(OUT / "network_q3.png", dpi=160)
    plt.close(figure)


def plot_budget():
    lengths = pd.read_csv(OUT / "explanation_length.csv")
    metrics = pd.read_csv(p.ROOT / "results" / "metrics.csv").query("split == 'test'")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    for model, label, color in [("Vanilla_reproduction", "Vanilla", BLUE), ("DirectLinks", "DirectLinks", ORANGE)]:
        quality = metrics[metrics.model == model].groupby("N").F1_Retail.mean()
        length = lengths[lengths.model == model].groupby("N").mean_length.mean()
        axes[0].plot(quality.index, quality, "-o", label=label, color=color)
        axes[1].plot(length.index, length, "-o", label=label, color=color)
    for axis, title in zip(axes, ["F1 для Retail", "Предикатов в объяснении"]):
        axis.set(xlabel="Число понятий N", xticks=p.NS, title=title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    figure.savefig(OUT / "budget.png", dpi=160)
    plt.close(figure)


def run():
    plot_lattice()
    plot_tertile_network()
    plot_budget()


if __name__ == "__main__":
    run()
