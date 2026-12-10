"""Строим графики по результатам"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pipeline as p

ROOT = Path(__file__).resolve().parent
BLUE = "#225E83"
ORANGE = "#C75C2B"


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / name, dpi=170)
    plt.close(fig)


def plot_spending(folder):
    """Показываем распределения закупок на train при seed = 42."""
    df, y = p.load_data()
    train = p.split_ids(y, 42)["train"]
    train_df = df.loc[train]
    train_y = y.loc[train]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, feature in zip(axes.flat, p.NUM):
        for label, color, name in [(0, BLUE, "HoReCa"), (1, ORANGE, "Retail")]:
            values = train_df.loc[train_y == label, feature]
            ax.hist(np.log1p(values), bins=16, alpha=0.5, color=color, label=name)
        ax.set_title(feature)
        ax.set_xlabel("log(1 + годовые закупки)")
        ax.set_ylabel("Число клиентов")
    axes.flat[0].legend()
    fig.suptitle("Распределения закупок на train, seed = 42")
    save_figure(fig, folder, "eda.png")


def plot_baselines(summary, folder):
    """Сравниваем обычные модели на исходных и бинарных признаках."""
    baseline_rows = summary[summary["N"] == 0]
    names = ["LogisticRegression", "SVM_RBF", "RandomForest", "kNN"]
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    variants = [
        (-0.18, "raw", BLUE, "Исходные признаки"),
        (0.18, "binary", ORANGE, "Бинарные признаки"),
    ]
    for offset, representation, color, label in variants:
        rows = baseline_rows[baseline_rows["representation"] == representation]
        rows = rows.set_index("model").loc[names]
        ax.bar(
            positions + offset, rows["mean"], width=0.34,
            yerr=rows["std"], capsize=4, color=color, label=label,
        )
    ax.set_xticks(positions, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 Retail: среднее и стандартное отклонение")
    ax.set_title("Четыре базовые модели на трёх разбиениях")
    ax.legend()
    save_figure(fig, folder, "baselines.png")


def plot_concept_counts(summary, folder):
    """Смотрим, как качество сетей зависит от числа выбранных понятий."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    variants = [
        ("Vanilla_reproduction", BLUE, "Vanilla: воспроизведение"),
        ("DirectLinks", ORANGE, "Сеть с прямыми связями"),
    ]
    for model, color, label in variants:
        rows = summary[summary["model"] == model].sort_values("N")
        ax.errorbar(
            rows["N"], rows["mean"], yerr=rows["std"],
            marker="o", capsize=5, color=color, label=label,
        )
    ax.set_xticks(p.NS)
    ax.set_ylim(0.68, 0.94)
    ax.set_xlabel("Число выбранных понятий N")
    ax.set_ylabel("F1 Retail: среднее и стандартное отклонение")
    ax.set_title("Сравнение сетей на трёх разбиениях")
    ax.legend()
    save_figure(fig, folder, "n_comparison.png")


def plot_confusion(results, folder):
    """Показываем правильные ответы и ошибки опорных сетей на тесте."""
    test = results[
        (results["split"] == "test") & (results["seed"] == 42) & (results["N"] == 10)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, model in zip(axes, ["Vanilla_reproduction", "DirectLinks"]):
        row = test[test["model"] == model].iloc[0]
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=60)
        for i in range(2):
            for j in range(2):
                color = "white" if matrix[i, j] > 30 else "black"
                ax.text(
                    j, i, str(matrix[i, j]), ha="center", va="center",
                    fontsize=18, color=color,
                )
        ax.set_xticks([0, 1], ["HoReCa", "Retail"])
        ax.set_yticks([0, 1], ["HoReCa", "Retail"])
        ax.set_xlabel("Прогноз модели")
        ax.set_ylabel("Правильный класс")
        ax.set_title("Vanilla" if model == "Vanilla_reproduction" else model)
    save_figure(fig, folder, "confusion_seed42_N10.png")


def plot_learning(results_folder, folder):
    """Показываем ошибку на train и validation и F1 на validation."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, color in [("Vanilla_reproduction", BLUE), ("DirectLinks", ORANGE)]:
        file = results_folder / "models" / f"42_10_{name}.loss.csv"
        history = pd.read_csv(file)
        label = "Vanilla" if name == "Vanilla_reproduction" else name
        axes[0].plot(history["epoch"], history["train_loss"], "--", label=f"{label}, train", color=color)
        axes[0].plot(history["epoch"], history["validation_loss"], label=f"{label}, val", color=color)
        axes[1].plot(history["epoch"], history["validation_F1_Retail"], label=label, color=color)
    for axis, metric in zip(axes, ["Cross-entropy", "F1 Retail (validation)"]):
        axis.set_xlabel("Эпоха обучения")
        axis.set_ylabel(metric)
        axis.legend(frameon=False)
    save_figure(fig, folder, "learning_curves.png")


def figures(results_dir=None):
    """Строим пять графиков по уже сохранённым результатам."""
    results_folder = Path(results_dir or ROOT / "results")
    folder = results_folder / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    results = pd.read_csv(results_folder / "metrics.csv")
    summary = pd.read_csv(results_folder / "summary.csv")
    plot_spending(folder)
    plot_baselines(summary, folder)
    plot_concept_counts(summary, folder)
    plot_confusion(results, folder)
    plot_learning(results_folder, folder)
    print(f"Графики сохранены в {folder}")


if __name__ == "__main__":
    figures()
