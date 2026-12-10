"""Эксперименты Vanilla из ноутбука с медианами и терцилями."""

import numpy as np
import pandas as pd
import torch

import pipeline as p
from src.analysis import CLASSES, baseline_explanations
from src.concepts import covering_edges, enumerate_concepts


def tertile_context(df, train):
    """Границы групп определяем на train, затем применяем ко всем клиентам."""
    limits = df.loc[train, p.NUM].quantile([1 / 3, 2 / 3])
    columns = {}
    conditions = {}
    for feature in p.NUM:
        low, high = limits[feature]
        levels = ["low", "mid", "high"]
        groups = pd.cut(df[feature], [-np.inf, low, high, np.inf], labels=levels)
        for level in levels:
            columns[f"{feature}_{level}"] = (groups == level).astype(int)
        conditions[f"{feature}_low"] = f"{feature} ≤ {low:.2f}"
        conditions[f"{feature}_mid"] = f"{low:.2f} < {feature} ≤ {high:.2f}"
        conditions[f"{feature}_high"] = f"{feature} > {high:.2f}"

    for value, name in [(1, "Lisbon"), (2, "Oporto"), (3, "Other")]:
        column = "Region = " + name
        columns[column] = (df.Region == value).astype(int)
        conditions[column] = column
    return pd.DataFrame(columns, index=df.index), limits, conditions


def coverage_first(candidates, limit):
    """Предпочитаем новый охват, затем высокий F1 и число новых клиентов."""
    remaining = list(candidates)
    covered = np.zeros_like(remaining[0]["extent"])
    selected = []
    for _ in range(min(limit, len(remaining))):
        def rank(concept):
            new_count = np.count_nonzero(concept["extent"] & ~covered)
            return (new_count > 0, concept["score"], new_count)

        best_index = max(range(len(remaining)), key=lambda index: rank(remaining[index]))
        best = remaining.pop(best_index)
        selected.append(best)
        covered |= best["extent"]
    return selected


def export_lattice(frame, train, ranking, out):
    """Сохраняем узлы и покрытие k-диаграммы до отбора."""
    concepts = enumerate_concepts(frame.loc[train], p.CONFIG["k"])
    chosen = {concept["concept_id"] for concept in ranking}
    pd.DataFrame([
        {
            "concept_id": index,
            "level": len(concept.intent),
            "intent": " OR ".join(frame.columns[list(concept.intent)]),
            "extent_count": int(concept.extent.sum()),
            "selected": index in chosen,
        }
        for index, concept in enumerate(concepts)
    ]).to_csv(out / "lattice_nodes.csv", index=False)
    pd.DataFrame(covering_edges(concepts), columns=["source", "target"]).to_csv(
        out / "lattice_edges.csv", index=False
    )


@torch.no_grad()
def export_tertile_examples(model, concepts, frame, conditions, df, y, ids, out):
    """Раскладываем разницу логитов по понятиям и выходным смещениям."""
    x = torch.tensor(frame.loc[ids["test"]].to_numpy(), dtype=torch.float32)
    logits, activations = model(x, return_activations=True)
    head = model.head.weight
    weight_gap = head[1] - head[0]
    bias_gap = float(model.head.bias[1] - model.head.bias[0])
    contributions = activations * weight_gap
    gap = contributions.sum(dim=1) + bias_gap
    np.testing.assert_allclose(gap.numpy(), (logits[:, 1] - logits[:, 0]).numpy(), atol=2e-6)
    scores = logits.softmax(dim=1)[:, 1].numpy()
    masks, initial, purities = p.graph_arrays(concepts, frame.loc[ids["train"]].to_numpy())
    names = [f"C{concept['concept_id']}" for concept in concepts]
    inputs = frame.columns.tolist()
    rows = []
    edge_rows = []
    for index, concept in enumerate(concepts):
        rows.append(dict(
            concept=names[index], extent_count=int(concept["extent"].sum()),
            intent=" OR ".join(inputs[j] for j in concept["intent"]),
            conditions=" OR ".join(conditions[inputs[j]] for j in concept["intent"]),
            purity_HoReCa=float(purities[index, 0]), purity_Retail=float(purities[index, 1]),
            initial_HoReCa=float(purities[index, 0]), initial_Retail=float(purities[index, 1]),
            learned_HoReCa=float(head[0, index]), learned_Retail=float(head[1, index]),
            abs_weight_gap=abs(float(weight_gap[index])),
        ))
        for label, class_name in enumerate(CLASSES):
            edge_rows.append((names[index], class_name, float(purities[index, label]), float(head[label, index])))
    for target, source in np.argwhere(masks):
        source_name = (inputs + names)[source]
        edge_rows.append((source_name, names[target], initial[target, source], float(model.edge[target, source])))
    cards = pd.DataFrame(rows).sort_values("abs_weight_gap", ascending=False)
    cards.to_csv(out / "concept_cards_q3.csv", index=False)
    pd.DataFrame(edge_rows, columns=["source", "target", "initial", "learned"]).to_csv(
        out / "network_q3_weights.csv", index=False
    )

    example_rows = []
    details = []
    focus = int(cards["abs_weight_gap"].idxmax())
    test_index = pd.Index(ids["test"])
    region_names = {1: "Lisbon", 2: "Oporto", 3: "Other"}
    for client in (309, 281):
        i = test_index.get_loc(client)
        active = frame.loc[client]
        nodes = []
        for j, concept in enumerate(concepts):
            matched = [conditions[inputs[k]] for k in concept["intent"] if active.iloc[k]]
            nodes.append(dict(
                concept=names[j], matched=matched, activation=float(activations[i, j]),
                contribution_Retail_minus_HoReCa=float(contributions[i, j]),
            ))
        predicted = CLASSES[int(scores[i] >= 0.5)]
        details.append(dict(
            row_id=client, true=CLASSES[y.loc[client]], predicted=predicted,
            spending=df.loc[client, p.NUM].to_dict(), region=region_names[df.at[client, "Region"]],
            active_inputs=[conditions[column] for column in frame if active[column]],
            bias_gap=bias_gap, logit_gap=float(gap[i]), probability_Retail=float(scores[i]),
            concepts=nodes,
        ))
        focus_contribution = contributions[i, focus]
        example_rows.append(dict(
            row_id=client, true=CLASSES[y.loc[client]], predicted=predicted,
            Grocery=int(df.at[client, "Grocery"]), Detergents_Paper=int(df.at[client, "Detergents_Paper"]),
            concept=names[focus], matched=" OR ".join(nodes[focus]["matched"]),
            activation=float(activations[i, focus]), contribution=float(focus_contribution),
            other_contributions_and_bias=float(gap[i] - focus_contribution),
            logit_gap=float(gap[i]), probability_Retail=float(scores[i]),
        ))
    p.save_json(out / "test_client_paths_q3.json", details)
    pd.DataFrame(example_rows).to_csv(out / "test_client_explanations_q3.csv", index=False)
    baseline_explanations(out, details, frame, "baseline_explanations_q3.json")


def run():
    df, labels = p.load_data()
    y = labels.to_numpy()
    seed = 42
    ids = p.split_ids(labels, seed)
    train, val, test = (ids[part] for part in ("train", "validation", "test"))
    out = p.ROOT / "outputs"
    out.mkdir(exist_ok=True)
    models = p.ROOT / "results" / "models"
    models.mkdir(parents=True, exist_ok=True)

    median, _ = p.binarize(df, train)
    tertiles, limits, conditions = tertile_context(df, train)
    limits.to_csv(out / "tertile_thresholds.csv", index_label="quantile")
    tertiles.loc[train].sum().rename("train_count").to_csv(out / "tertile_train_counts.csv")
    budget_rows = []
    binning_rows = []
    for name, frame in [("median", median), ("tertiles", tertiles)]:
        X = frame.to_numpy(dtype=np.float32)
        candidates = p.enumerate_concepts(X[train], y[train], k=p.CONFIG["k"])
        candidates = [c for c in candidates if len(c["intent"]) >= 2]
        ranking = coverage_first(candidates, max(p.NS))
        sizes = p.NS if name == "median" else [p.CONFIG["reference_N"]]
        if name == "median":
            export_lattice(frame, train, ranking[:p.CONFIG["reference_N"]], out)
        for n in sizes:
            concepts = ranking[:n]
            scores, details, model = p.fit_network(
                X, y, ids, concepts, False, seed, models / f"42_{n}_{name}_coverage_first"
            )
            metrics = p.metrics(y[val], scores[val])
            if name == "median":
                extents = np.stack([c["extent"] for c in concepts])
                budget_rows.append(dict(
                    N=n, coverage=float(extents.any(axis=0).mean()),
                    predicates=len({attr for c in concepts for attr in c["intent"]}),
                    mean_purity=np.mean([max(c["purity"], 1 - c["purity"]) for c in concepts]),
                    F1_Retail=metrics["F1_Retail"], accuracy=metrics["accuracy"], **details,
                ))
            if n == p.CONFIG["reference_N"]:
                for split, indices in [("validation", val), ("test", test)]:
                    binning_rows.append(dict(
                        binning=name, split=split, inputs=frame.shape[1], candidates=len(candidates),
                        closed_concepts=sum(1 for _ in p.closed_intents(X[train], p.CONFIG["k"])),
                        **p.metrics(y[indices], scores[indices]), **details,
                    ))

    export_tertile_examples(model, concepts, tertiles, conditions, df, labels, ids, out)
    experiments = [dict(activation="sigmoid", initialization="conditional", **metrics, **details)]
    for activation, initialization in [("relu", "conditional"), ("gelu", "conditional"), ("sigmoid", "random")]:
        scores, details, _ = p.fit_network(
            X, y, ids, concepts, False, seed, models / f"42_{activation}_{initialization}_tertiles",
            activation=activation, initialization=initialization,
        )
        experiments.append(dict(
            activation=activation, initialization=initialization,
            **p.metrics(y[val], scores[val]), **details,
        ))
    pd.DataFrame(budget_rows).to_csv(out / "coverage_first_budget.csv", index=False)
    pd.DataFrame(binning_rows).to_csv(out / "coverage_first_binning.csv", index=False)
    pd.DataFrame(experiments).to_csv(out / "tertile_validation_experiments.csv", index=False)


if __name__ == "__main__":
    run()
