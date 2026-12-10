"""Обучение моделей Neural FCA и сохранение результатов эксперимента."""

import argparse
import copy
import hashlib
import importlib.metadata
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "wholesale_customers.csv"
NUM = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
SEEDS = [42, 17, 2026]
NS = [4, 10, 20, 30]

# Обе версии сети используют одинаковые настройки обучения.
CONFIG = {
    "target": "Channel",
    "positive_class": "Retail",
    "primary_metric": "F1_Retail",
    "seeds": SEEDS,
    "test_size": 0.2,
    "validation_size_of_remaining": 0.25,
    "quantile": 0.5,
    "k": 3,
    "min_support": 0.05,
    "N": NS,
    "reference_N": 10,
    "optimizer": "Adam",
    "lr": 0.01,
    "weight_decay": 0.001,
    "max_epochs": 1500,
    "patience": 150,
    "validation_every": 10,
    "decision_threshold": 0.5,
    "activation": "sigmoid(4*z)",
    "initialization": "Условные вероятности",
    "architecture": "Сеть на выбранных дизъюнктивных понятиях",
    "modification": "Прямые связи от входных признаков к классам",
}


def save_json(path, data):
    """Сохраняем словарь или список в читаемый JSON-файл."""
    text = json.dumps(data, ensure_ascii=False, indent=2)
    Path(path).write_text(text, encoding="utf-8")


def load_data():
    """Читаем исходную таблицу и выделяем правильные ответы."""
    df = pd.read_csv(DATA)
    if df.isna().any().any():
        raise ValueError("В исходной таблице есть пропуски.")
    # Индекс строки — номер клиента, начиная с нуля, а не признак модели.
    df.index.name = "row_id"
    y = (df["Channel"] == 2).astype(int)
    return df, y


def split_ids(y, seed):
    """Делим номера клиентов на 60% train, 20% validation и 20% test."""
    all_ids = np.arange(len(y))
    train_and_validation, test = train_test_split(
        all_ids, test_size=0.2, stratify=y, random_state=seed,
    )
    train, validation = train_test_split(
        train_and_validation,
        test_size=0.25,
        stratify=y.iloc[train_and_validation],
        random_state=seed,
    )
    return {
        "train": np.sort(train),
        "validation": np.sort(validation),
        "test": np.sort(test),
    }


def binarize(df, train):
    """Создаём 12 проверок расходов и 3 индикатора региона."""
    # Медианы вычисляем только по обучающим клиентам.
    thresholds = df.loc[train, NUM].quantile(0.5)
    columns = {}
    for feature in NUM:
        threshold = thresholds[feature]
        columns[feature + " <= median"] = (df[feature] <= threshold).astype(int)
        columns[feature + " > median"] = (df[feature] > threshold).astype(int)
    for number, name in {1: "Lisbon", 2: "Oporto", 3: "Other"}.items():
        columns["Region = " + name] = (df["Region"] == number).astype(int)
    return pd.DataFrame(columns, index=df.index), thresholds


def closed_intents(X, k):
    """Возвращаем замкнутые непустые интенты и их экстенты."""
    X = np.asarray(X, dtype=bool)
    for size in range(1, k + 1):
        for intent in itertools.combinations(range(X.shape[1]), size):
            # Достаточно выполнить хотя бы один предикат: логическое ИЛИ.
            extent = X[:, intent].any(axis=1)
            # Замыкание добавляет признаки, отсутствующие за пределами охвата.
            outside = X[~extent]
            closure = tuple(np.flatnonzero(~outside.any(axis=0)))
            if closure == intent:
                yield intent, extent


def enumerate_concepts(X, y, k=3, min_support=0.05):
    """Считаем поддержку и качество понятий на train."""
    y = np.asarray(y)
    class_counts = np.bincount(y, minlength=2)
    candidates = []
    for concept_id, (intent, extent) in enumerate(closed_intents(X, k)):
        support = float(extent.mean())
        if not min_support <= support <= 1 - min_support:
            continue
        counts = np.bincount(y[extent], minlength=2)
        f1 = 2 * counts / (extent.sum() + class_counts)
        candidates.append({
            "concept_id": concept_id,
            "intent": [int(index) for index in intent],
            "extent": extent,
            "support": support,
            "purity": float(y[extent].mean()),
            "f1_HoReCa": float(f1[0]),
            "f1_Retail": float(f1[1]),
            "score": float(max(f1)),
        })
    return candidates


def select_concepts(candidates, n):
    """Выбираем качественные понятия с новым охватом и меньшим повторением."""
    if not candidates:
        raise ValueError("Понятия не найдены. Проверьте параметры бинаризации.")
    selected = []
    remaining = list(range(len(candidates)))
    covered = np.zeros(len(candidates[0]["extent"]), dtype=bool)
    while remaining and len(selected) < n:
        best_index = None
        best_score = -float("inf")
        for index in remaining:
            concept = candidates[index]
            extent = concept["extent"]
            novelty = float((extent & ~covered).sum() / max(extent.sum(), 1))
            redundancy = 0.0
            for chosen_index in selected:
                chosen = candidates[chosen_index]["extent"]
                # Сходство Жаккара: пересечение охватов / объединение охватов.
                similarity = float((extent & chosen).sum() / (extent | chosen).sum())
                redundancy = max(redundancy, similarity)
            score = concept["score"] + 0.15 * novelty - 0.10 * redundancy
            if score > best_score:
                best_score = score
                best_index = index
        selected.append(best_index)
        remaining.remove(best_index)
        covered = covered | candidates[best_index]["extent"]
    return [candidates[index] for index in selected]


def graph_arrays(concepts, X):
    """Строим ближайшие связи между входными признаками и выбранными понятиями."""
    input_count = X.shape[1]
    concept_count = len(concepts)
    intents = []
    extents = []
    for index in range(input_count):
        intents.append(frozenset([index]))
        extents.append(X[:, index].astype(bool))
    for concept in concepts:
        intents.append(frozenset(concept["intent"]))
        extents.append(concept["extent"])
    shape = (concept_count, input_count + concept_count)
    masks = np.zeros(shape, dtype=np.float32)
    probabilities = np.zeros(shape, dtype=np.float32)
    for target_index in range(concept_count):
        target = input_count + target_index
        smaller = []
        for index in range(len(intents)):
            if intents[index] < intents[target]:
                smaller.append(index)
        for source in smaller:
            # Ребро нужно, если между узлами нет промежуточного понятия.
            has_middle = False
            for middle in smaller:
                if intents[source] < intents[middle] < intents[target]:
                    has_middle = True
                    break
            if not has_middle:
                masks[target_index, source] = 1
                probabilities[target_index, source] = np.mean(
                    extents[target][extents[source]]
                )
    purities = []
    for concept in concepts:
        retail_share = concept["purity"]
        purities.append([1 - retail_share, retail_share])
    return masks, probabilities, np.array(purities, dtype=np.float32)


class ConceptDAG(nn.Module):
    """Сеть на понятиях с необязательными прямыми связями к классам."""

    def __init__(self, masks, probs, purities, direct=False, *,
                 activation="sigmoid", initialization="conditional", seed=42):
        """Создаём веса, смещения и при необходимости прямые связи."""
        super().__init__()
        self.activation = activation
        self.n = masks.shape[0]
        self.m = masks.shape[1] - self.n
        # Маска оставляет только разрешённые связи между узлами.
        self.register_buffer("mask", torch.tensor(masks))
        self.edge = nn.Parameter(torch.tensor(probs))
        self.bias = nn.Parameter(torch.full((self.n,), -0.5))
        self.head = nn.Linear(self.n, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(purities.T))
            self.head.bias.zero_()
            if initialization == "random":
                rng = np.random.default_rng(seed)
                edge = rng.uniform(-1, 1, probs.shape).astype(np.float32) * masks
                head = rng.uniform(-1, 1, self.head.weight.shape).astype(np.float32)
                self.edge.copy_(torch.from_numpy(edge))
                self.head.weight.copy_(torch.from_numpy(head))
        self.skip = None
        if direct:
            self.skip = nn.Linear(self.m, 2, bias=False)
            # Нулевые прямые веса дают тот же начальный прогноз, что и Vanilla.
            nn.init.zeros_(self.skip.weight)

    def forward(self, x, suppress=None, return_activations=False):
        """Проводим признаки через понятия и получаем оценки двух классов."""
        activations = x.new_zeros((len(x), self.n))
        weights = self.edge * self.mask
        if suppress is not None:
            keep = x.new_ones(self.n)
            keep[suppress] = 0
        # За k проходов сигнал проходит все уровни диаграммы.
        for _ in range(CONFIG["k"]):
            inputs = torch.cat([x, activations], dim=1)
            weighted_sum = nn.functional.linear(inputs, weights, self.bias)
            if self.activation == "sigmoid":
                activations = torch.sigmoid(4 * weighted_sum)
            elif self.activation == "relu":
                activations = nn.functional.relu(weighted_sum)
            elif self.activation == "gelu":
                activations = nn.functional.gelu(weighted_sum)
            else:
                raise ValueError(f"Неизвестная активация: {self.activation}")
            if suppress is not None:
                activations = activations * keep
        logits = self.head(activations)
        if self.skip is not None:
            logits = logits + self.skip(x)
        return (logits, activations) if return_activations else logits

    def effective_parameters(self):
        """Считаем используемые веса и смещения без запрещённых связей."""
        count = int(self.mask.sum()) + self.n + 2 * self.n + 2
        if self.skip is not None:
            count += 2 * self.m
        return count


def fit_network(X, y, ids, concepts, direct, seed, out, *,
                activation="sigmoid", initialization="conditional"):
    """Обучаем сеть и возвращаем прогнозы лучшей эпохи по validation loss."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train = ids["train"]
    validation = ids["validation"]
    masks, probs, purities = graph_arrays(concepts, X[train])
    model = ConceptDAG(masks, probs, purities, direct, activation=activation,
                       initialization=initialization, seed=seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"],
    )
    loss_function = nn.CrossEntropyLoss()
    features = torch.tensor(X, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        train_logits = model(features[train])
        train_loss = loss_function(train_logits, labels[train])
        train_loss.backward()
        optimizer.step()
        if epoch % CONFIG["validation_every"] != 0:
            continue
        model.eval()
        with torch.no_grad():
            validation_logits = model(features[validation])
            validation_loss = float(loss_function(validation_logits, labels[validation]))
            validation_prediction = validation_logits.softmax(dim=1)[:, 1] >= 0.5
            validation_positive = labels[validation] == 1
            tp = int((validation_prediction & validation_positive).sum())
            denominator = int(validation_prediction.sum() + validation_positive.sum())
        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss.detach()),
            "validation_loss": validation_loss,
            "validation_F1_Retail": 2 * tp / denominator if denominator else 0.0,
        })
        if validation_loss < best_loss - 0.00001:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += CONFIG["validation_every"]
        if epochs_without_improvement >= CONFIG["patience"]:
            break
    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = model(features).softmax(dim=1)[:, 1].numpy()
    checkpoint = {
        "state_dict": best_state,
        "masks": masks.tolist(),
        "probs": probs.tolist(),
        "purities": purities.tolist(),
        "direct": direct,
        "seed": seed,
        "config": CONFIG,
        "initialization": initialization,
        "activation": activation,
    }
    torch.save(checkpoint, out.with_suffix(".pt"))
    pd.DataFrame(history).to_csv(out.with_suffix(".loss.csv"), index=False)
    details = {
        "seconds": elapsed,
        "seconds_per_epoch": elapsed / epoch,
        "epochs": epoch,
        "best_epoch": best_epoch,
        "parameters": model.effective_parameters(),
        "edges": int(masks.sum()),
    }
    return scores, details, model


def metrics(y, scores):
    """Сравниваем правильные ответы с прогнозами модели."""
    predictions = (np.asarray(scores) >= 0.5).astype(int)
    matrix = confusion_matrix(y, predictions)
    return {
        "F1_Retail": f1_score(y, predictions, zero_division=0),
        "F1_macro": f1_score(y, predictions, average="macro"),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y, scores),
        "TN": int(matrix[0, 0]),
        "FP": int(matrix[0, 1]),
        "FN": int(matrix[1, 0]),
        "TP": int(matrix[1, 1]),
    }


def make_baselines(seed):
    """Создаём четыре обычные модели с фиксированными параметрами."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000, random_state=seed),
        "SVM_RBF": SVC(C=1, gamma="scale", random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1,
        ),
        "kNN": KNeighborsClassifier(n_neighbors=9),
    }


def raw_preprocessor():
    """Логарифмируем и масштабируем расходы, регион кодируем индикаторами."""
    spending = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    region = OneHotEncoder(
        categories=[[1, 2, 3]], handle_unknown="ignore", sparse_output=False,
    )
    return ColumnTransformer([
        ("spending", spending, NUM),
        ("region", region, ["Region"]),
    ])


def save_handoff(folder, binary, y, ids, thresholds):
    """Готовим признаки, метки, пороги и индексы для студента 2."""
    folder.mkdir(exist_ok=True)
    split_indices = {}
    for part, indices in ids.items():
        split_indices[part] = indices.tolist()
        binary.loc[indices].to_csv(folder / f"X_{part}.csv")
        y.loc[indices].rename("Retail").to_csv(folder / f"y_{part}.csv")
    save_json(folder / "split_indices.json", split_indices)
    save_json(folder / "thresholds.json", thresholds.to_dict())
    binary.to_csv(folder / "binary_context.csv")
    y.rename("Retail").to_csv(folder / "labels.csv")
    predicates = []
    for index, name in enumerate(binary.columns):
        expression = name
        if "median" in name:
            feature = name.split(" ")[0]
            expression = name.replace("median", str(float(thresholds[feature])))
        predicates.append({"index": index, "name": name, "expression": expression})
    save_json(folder / "predicates.json", predicates)
    return predicates


def record_results(records, predictions, ids, y, scores, info):
    """Добавляем метрики двух выборок и отдельные прогнозы test-клиентов."""
    for part in ["validation", "test"]:
        indices = ids[part]
        row = info.copy()
        row["split"] = part
        row.update(metrics(y[indices], scores[indices]))
        records.append(row)
    for index in ids["test"]:
        predictions.append({
            "seed": info["seed"],
            "model": info["model"],
            "representation": info["representation"],
            "N": info["N"],
            "row_id": int(index),
            "y_true": int(y[index]),
            "score": float(scores[index]),
            "y_pred": int(scores[index] >= 0.5),
        })


def run(output=None):
    """Последовательно выполняем весь эксперимент для трёх разбиений."""
    out = Path(output or ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    for name in ["handoff", "models", "figures"]:
        (out / name).mkdir(exist_ok=True)
    df, y = load_data()
    answers = y.to_numpy()
    records = []
    predictions = []
    save_json(out / "config.json", CONFIG)
    audit = {
        "shape": list(df.shape),
        "missing": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {},
        "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }
    for label, count in df["Channel"].value_counts().items():
        audit["class_counts"][str(label)] = int(count)
    save_json(out / "data_audit.json", audit)
    df.describe().to_csv(out / "descriptive_statistics.csv")
    df.groupby("Channel")[NUM].median().to_csv(out / "spending_medians_by_class.csv")
    for seed in SEEDS:
        print(f"Разбиение seed = {seed}", flush=True)
        folder = out / "handoff" / str(seed)
        ids = split_ids(y, seed)
        binary, thresholds = binarize(df, ids["train"])
        X = binary.to_numpy(dtype=np.float32)
        predicates = save_handoff(folder, binary, y, ids, thresholds)

        # Обычные модели обучаем на тех же клиентах, что и нейросети.
        for representation in ["raw", "binary"]:
            for name, estimator in make_baselines(seed).items():
                if representation == "raw":
                    data = df.drop(columns="Channel")
                    model = make_pipeline(raw_preprocessor(), estimator)
                else:
                    data = binary
                    model = estimator
                started = time.perf_counter()
                model.fit(data.iloc[ids["train"]], y.iloc[ids["train"]])
                elapsed = time.perf_counter() - started
                if name == "SVM_RBF":
                    # Это оценка для ранжирования, а не калиброванная вероятность.
                    decision_scores = model.decision_function(data)
                    scores = 1 / (1 + np.exp(-decision_scores))
                else:
                    scores = model.predict_proba(data)[:, 1]
                info = {
                    "seed": seed, "model": name, "representation": representation,
                    "N": 0, "seconds": elapsed,
                }
                record_results(records, predictions, ids, answers, scores, info)

        candidates = enumerate_concepts(X[ids["train"]], answers[ids["train"]])
        # Понятия с одним признаком уже представлены входами сети.
        candidates = [c for c in candidates if len(c["intent"]) >= 2]
        if len(candidates) < max(NS):
            raise ValueError(f"Для эксперимента нужно 30 понятий, найдено {len(candidates)}.")
        ranking = select_concepts(candidates, max(NS))
        concept_rows = []
        for rank, concept in enumerate(ranking, start=1):
            row = concept.copy()
            del row["extent"]
            descriptions = []
            for index in concept["intent"]:
                descriptions.append(predicates[index]["expression"])
            row["rank"] = rank
            row["extent_row_ids"] = ids["train"][concept["extent"]].tolist()
            row["description"] = " OR ".join(descriptions)
            concept_rows.append(row)
        save_json(folder / "selected_concepts.json", concept_rows)
        save_json(folder / "concept_statistics.json", {
            "candidate_count": len(candidates), "k": 3, "hidden_min_intent": 2,
        })
        for n in NS:
            concepts = ranking[:n]
            extents = np.stack([c["extent"] for c in concepts])
            coverage = float(extents.any(axis=0).mean())
            for direct in [False, True]:
                name = "DirectLinks" if direct else "Vanilla_reproduction"
                print(f"  N = {n}, модель {name}", flush=True)
                model_path = out / "models" / f"{seed}_{n}_{name}"
                scores, details, model = fit_network(
                    X, answers, ids, concepts, direct, seed, model_path,
                )
                info = {
                    "seed": seed, "model": name, "representation": "binary",
                    "N": n, "coverage": coverage, "candidates": len(candidates),
                    "mean_extent_size": float(extents.sum(axis=1).mean()),
                }
                info.update(details)
                record_results(records, predictions, ids, answers, scores, info)
                # Связи опорной сети пригодятся для объяснения прогнозов.
                if seed == 42 and n == 10:
                    masks, initial, purities = graph_arrays(concepts, X[ids["train"]])
                    edges = []
                    for target, source in zip(*np.where(masks)):
                        if source < X.shape[1]:
                            source_name = "attribute_" + str(source)
                        else:
                            source_name = "concept_" + str(source - X.shape[1] + 1)
                        edges.append({
                            "source": source_name,
                            "target": "concept_" + str(target + 1),
                            "initial_probability": float(initial[target, source]),
                            "learned_weight": float(model.edge.detach()[target, source]),
                        })
                    save_json(out / "models" / f"{name}_edges.json", edges)
                    if direct:
                        weights = pd.DataFrame(
                            model.skip.weight.detach().numpy().T,
                            index=binary.columns,
                            columns=["HoReCa", "Retail"],
                        )
                        weights.to_csv(out / "models" / "direct_link_weights.csv")
        # Промежуточное сохранение не даёт потерять готовые разбиения.
        pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(out / "test_predictions.csv", index=False)

    results = pd.DataFrame(records)
    test = results[results["split"] == "test"]
    summary = test.groupby(["model", "representation", "N"])["F1_Retail"]
    summary = summary.agg(["mean", "std", "min", "max"]).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    networks = test[test["model"].isin(["DirectLinks", "Vanilla_reproduction"])]
    pairs = networks.pivot(index=["seed", "N"], columns="model", values="F1_Retail")
    pairs["delta_Direct_minus_Vanilla"] = pairs["DirectLinks"] - pairs["Vanilla_reproduction"]
    pairs.to_csv(out / "paired_differences.csv")
    versions = {}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "torch"]:
        versions[package] = importlib.metadata.version(package)
    save_json(out / "environment.json", {
        "python": platform.python_version(), "packages": versions,
    })
    print(summary.to_string(index=False), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Эксперимент Neural FCA")
    parser.add_argument("--output", help="Папка для новых результатов")
    arguments = parser.parse_args()
    run(arguments.output)
