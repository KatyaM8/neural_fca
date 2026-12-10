"""Проверки, дополнительные эксперименты и объяснения прогнозов."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.tree import DecisionTreeClassifier

import pipeline as p
from src.concepts import conditional_probability, covering_edges, enumerate_concepts


CLASSES = ["HoReCa", "Retail"]
RESULTS = p.ROOT / "results"


def verify_toy_context():
    x = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    concepts = enumerate_concepts(x, k=2)
    assert len(concepts) == 6 and len(covering_edges(concepts)) == 6
    assert np.flatnonzero(concepts[3].extent).tolist() == [0, 1, 2]
    assert (0, 3) in covering_edges(concepts)
    assert conditional_probability(concepts[0], concepts[3]) == 1
    duplicates = enumerate_concepts(np.array([[1, 1], [0, 0]]), k=2)
    assert [concept.intent for concept in duplicates] == [(0, 1)]


def verify_handoff():
    df, y = p.load_data()
    audits = []
    for seed in p.SEEDS:
        folder = RESULTS / "handoff" / str(seed)
        ids = p.split_ids(y, seed)
        binary, _ = p.binarize(df, ids["train"])
        assert len(np.unique(np.concatenate(list(ids.values())))) == len(df)
        for part, indices in ids.items():
            stored_x = pd.read_csv(folder / f"X_{part}.csv", index_col="row_id")
            pd.testing.assert_frame_equal(stored_x, binary.loc[indices], check_dtype=False)
            stored_y = pd.read_csv(folder / f"y_{part}.csv", index_col="row_id").iloc[:, 0]
            pd.testing.assert_series_equal(stored_y, y.loc[indices], check_names=False, check_dtype=False)
        train_x = binary.loc[ids["train"]].to_numpy(dtype=bool)
        start = time.perf_counter()
        lattice = list(p.closed_intents(train_x, k=p.CONFIG["k"]))
        lattice_seconds = time.perf_counter() - start
        independent_lattice = enumerate_concepts(train_x, k=p.CONFIG["k"])
        assert [intent for intent, _ in lattice] == [c.intent for c in independent_lattice]
        for (_, extent), concept in zip(lattice, independent_lattice):
            np.testing.assert_array_equal(extent, concept.extent)
        independently_built = {
            concept.intent: concept.extent
            for concept in independent_lattice
            if len(concept.intent) >= 2 and 0.05 <= concept.support <= 0.95
        }
        original = p.enumerate_concepts(train_x, y.loc[ids["train"]].to_numpy())
        original = [concept for concept in original if len(concept["intent"]) >= 2]
        assert set(independently_built) == {tuple(concept["intent"]) for concept in original}
        for concept in original:
            assert np.array_equal(independently_built[tuple(concept["intent"])], concept["extent"])
        selected = p.select_concepts(original, 10)
        masks, probabilities, _ = p.graph_arrays(selected, train_x)
        assert np.all(probabilities[masks.astype(bool)] == 1)
        input_count = binary.shape[1]
        reduced_lattice = independent_lattice[:input_count] + [
            independent_lattice[concept["concept_id"]] for concept in selected
        ]
        assert all(c.intent == (i,) for i, c in enumerate(reduced_lattice[:input_count]))
        expected = {(target - input_count, source) for source, target in covering_edges(reduced_lattice)}
        assert expected == set(zip(*np.where(masks)))
        # Прямые связи с нулевыми весами сохраняют исходные логиты Vanilla.
        _, _, purities = p.graph_arrays(selected, train_x)
        vanilla = p.ConceptDAG(masks, probabilities, purities)
        direct = p.ConceptDAG(masks, probabilities, purities, direct=True)
        features = torch.tensor(train_x[:5], dtype=torch.float32)
        torch.testing.assert_close(vanilla(features), direct(features), rtol=0, atol=0)
        audits.append(dict(seed=seed, train=len(ids["train"]), validation=len(ids["validation"]),
                           test=len(ids["test"]), predicates=binary.shape[1],
                           closed_concepts=len(lattice), closed_intents_seconds=lattice_seconds,
                           covering_edges=len(covering_edges(independent_lattice)),
                           validated_candidates=len(original)))
    return pd.DataFrame(audits)


def alternative_binning(df, y, train, strategy):
    """Все границы и отбрасывание констант определяются на train."""
    binary = {}
    for feature in p.NUM:
        values = df[feature]
        fitted = values.loc[train]
        if strategy == "quantiles_3":
            thresholds = fitted.quantile([1 / 3, 2 / 3]).to_numpy()
        elif strategy == "equal_width_3":
            thresholds = np.linspace(fitted.min(), fitted.max(), 4)[1:-1]
        elif strategy == "entropy_stump":
            tree = DecisionTreeClassifier(criterion="entropy", max_depth=1, min_samples_leaf=15)
            tree.fit(df.loc[train, [feature]], y.loc[train])
            thresholds = tree.tree_.threshold[tree.tree_.feature >= 0]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        bins = np.searchsorted(np.unique(thresholds), values.to_numpy(), side="left")
        for index in sorted(set(bins[train])):
            column = bins == index
            if column[train].all():
                continue
            binary[f"{feature} bin {index}"] = column
    for value in (1, 2, 3):
        binary[f"Region = {value}"] = df.Region == value
    return pd.DataFrame(binary, index=df.index)


def validation_experiments(out):
    """Меняем один фактор вокруг фиксированной конфигурации."""
    df, y_series = p.load_data()
    y = y_series.to_numpy()
    ids = p.split_ids(y_series, seed=42)
    train = ids["train"]
    val = ids["validation"]
    baseline, _ = p.binarize(df, train)
    settings = [
        ("опора", "median", "f1", "sigmoid", "conditional"),
        ("бинаризация", "quantiles_3", "f1", "sigmoid", "conditional"),
        ("бинаризация", "equal_width_3", "f1", "sigmoid", "conditional"),
        ("бинаризация", "entropy_stump", "f1", "sigmoid", "conditional"),
        ("отбор", "median", "purity", "sigmoid", "conditional"),
        ("отбор", "median", "alpha_0.25", "sigmoid", "conditional"),
        ("отбор", "median", "alpha_0.75", "sigmoid", "conditional"),
        ("активация", "median", "f1", "relu", "conditional"),
        ("активация", "median", "f1", "gelu", "conditional"),
        ("инициализация", "median", "f1", "sigmoid", "random"),
    ]
    rows = []
    with TemporaryDirectory() as temp:
        for i, (factor, scaling, selector, activation, init) in enumerate(settings):
            frame = baseline if scaling == "median" else alternative_binning(df, y_series, train, scaling)
            x = frame.to_numpy(dtype=np.float32)
            candidates = [c for c in p.enumerate_concepts(x[train], y[train]) if len(c["intent"]) >= 2]
            if selector != "f1":
                for concept in candidates:
                    mask = concept["extent"]
                    precision = np.bincount(y[train][mask], minlength=2) / mask.sum()
                    recall = np.bincount(y[train][mask], minlength=2) / np.bincount(y[train], minlength=2)
                    if selector == "purity":
                        score = precision
                    else:
                        alpha = float(selector.removeprefix("alpha_"))
                        score = alpha * precision + (1 - alpha) * recall
                    concept["score"] = float(max(score))
            concepts = p.select_concepts(candidates, 10)
            scores, info, _ = p.fit_network(x, y, ids, concepts, False, 42,
                                             Path(temp) / f"experiment_{i}", activation=activation,
                                             initialization=init)
            row = dict(factor=factor, scaling=scaling, selection=selector, activation=activation,
                       init=init, attributes=frame.shape[1], candidates=len(candidates),
                       N=len(concepts), **p.metrics(y[val], scores[val]), **info)
            rows.append(row)
            print(f"{factor:16s} {scaling:14s} {selector:12s} {activation:7s} {init:11s} {row['F1_Retail']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation_experiments.csv", index=False)
    return table


def read_network(seed, n, name):
    checkpoint = torch.load(RESULTS / "models" / f"{seed}_{n}_{name}.pt",
                            map_location="cpu", weights_only=True)
    model = p.ConceptDAG(np.array(checkpoint["masks"], dtype=np.float32),
                         np.array(checkpoint["probs"], dtype=np.float32),
                         np.array(checkpoint["purities"], dtype=np.float32),
                         checkpoint["direct"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


@torch.no_grad()
def explain_batch(model, features, concepts):
    """Снижение исходного отрыва класса при обнулении одного узла."""
    x = torch.tensor(features, dtype=torch.float32)
    logits, activations = model(x, return_activations=True)
    scores = logits.softmax(dim=1).numpy()
    winner = (scores[:, 1] >= 0.5).astype(int)
    winner = torch.as_tensor(winner)
    margin = (2 * winner - 1) * (logits[:, 1] - logits[:, 0])
    drops = []
    for index in range(len(concepts)):
        masked_logits = model(x, suppress=index)
        masked_margin = (2 * winner - 1) * (masked_logits[:, 1] - masked_logits[:, 0])
        drops.append((margin - masked_margin).numpy())
    drops = np.stack(drops, axis=1)
    leading = []
    lengths = []
    for row in drops:
        order = np.argsort(-row, kind="stable")
        top = [int(index) for index in order if row[index] > 1e-7][:3]
        leading.append(top)
        lengths.append(len({attribute for index in top for attribute in concepts[index]["intent"]}))
    return scores, logits.numpy(), activations.numpy(), drops, leading, lengths


def collect_explanations(out):
    df, y = p.load_data()
    results = []
    cases = []
    cards = []
    edges = []
    all_cases = []
    for seed in p.SEEDS:
        ids = p.split_ids(y, seed)
        frame, thresholds = p.binarize(df, ids["train"])
        test_ids = ids["test"]
        inputs = frame.loc[test_ids].to_numpy()
        definitions = json.loads((RESULTS / "handoff" / str(seed) / "selected_concepts.json").read_text())
        for n in p.NS:
            concepts = definitions[:n]
            for name in ("Vanilla_reproduction", "DirectLinks"):
                model, checkpoint = read_network(seed, n, name)
                scores, logits, activation, drops, leading, lengths = explain_batch(model, inputs, concepts)
                results.append(dict(seed=seed, N=n, model=name, mean_length=np.mean(lengths),
                                    explained_fraction=np.mean(np.array(lengths) > 0),
                                    hidden_2=sum(len(c["intent"]) == 2 for c in concepts),
                                    hidden_3=sum(len(c["intent"]) == 3 for c in concepts)))
                if (seed, n, name) != (42, 10, "Vanilla_reproduction"):
                    continue
                head = model.head.weight.detach().numpy()
                for j, concept in enumerate(concepts):
                    cards.append(dict(concept_id=j + 1, intent=concept["description"],
                                      extent_count=len(concept["extent_row_ids"]),
                                      extent_row_ids=concept["extent_row_ids"],
                                      purity_Retail=concept["purity"], purity_HoReCa=1 - concept["purity"],
                                      support=concept["support"],
                                      initial=checkpoint["purities"][j], learned=head[:, j].tolist(),
                                      weight_difference=float(head[1, j] - head[0, j]),
                                      F1_Retail=concept["f1_Retail"]))
                cards.sort(key=lambda c: -max(abs(w) for w in c["learned"]))
                for i, row_id in enumerate(test_ids):
                    pred = int(scores[i, 1] >= 0.5)
                    contributions = []
                    for j in leading[i]:
                        concept = concepts[j]
                        contributions.append(dict(concept_id=j + 1, intent=concept["description"],
                                                  matches=[frame.columns[k] for k in concept["intent"] if inputs[i, k]],
                                                  activation=float(activation[i, j]),
                                                  learned=head[:, j].tolist(),
                                                  direct_logits=(head[:, j] * activation[i, j]).tolist(),
                                                  margin_drop=float(drops[i, j])))
                    record = dict(row_id=int(row_id), true=CLASSES[y.loc[row_id]], predicted=CLASSES[pred],
                                  scores=scores[i].tolist(), logits=logits[i].tolist(), length=lengths[i],
                                  spending=df.loc[row_id, p.NUM].to_dict(), thresholds=thresholds.to_dict(),
                                  contributions=contributions)
                    all_cases.append(record)
                for correct in (True, False):
                    matching = [c for c in all_cases if (c["true"] == c["predicted"]) == correct and c["contributions"]]
                    if matching:
                        candidates = [case for case in matching if case["contributions"][0]["matches"]]
                        cases.append(min(candidates or matching, key=lambda c: (c["length"], -abs(c["scores"][1] - 0.5))))
                mask = np.array(checkpoint["masks"], dtype=bool)
                initial = np.array(checkpoint["probs"])
                learned = model.edge.detach().numpy()
                for i, j in zip(*np.where(mask)):
                    edges.append(dict(source=f"x{j+1}" if j < frame.shape[1] else f"C{j-frame.shape[1]+1}",
                                      target=f"C{i+1}", initial=float(initial[i,j]), learned=float(learned[i,j])))
                for j in range(len(concepts)):
                    for k, label in enumerate(CLASSES):
                        edges.append(dict(source=f"C{j+1}", target=label,
                                          initial=checkpoint["purities"][j][k], learned=float(head[k,j])))
    pd.DataFrame(results).to_csv(out / "explanation_length.csv", index=False)
    pd.DataFrame(edges).to_csv(out / "weights.csv", index=False)
    p.save_json(out / "concepts.json", cards)
    p.save_json(out / "examples.json", cases)
    pd.DataFrame([
        dict(row_id=case["row_id"], true=case["true"], predicted=case["predicted"],
             length=case["length"], retail_probability=case["scores"][1])
        for case in all_cases
    ]).to_csv(out / "explanation_audit.csv", index=False)
    return cases


def baseline_explanations(out, cases, frame=None, filename="baseline_explanations.json"):
    df, y = p.load_data()
    ids = p.split_ids(y, 42)
    if frame is None:
        frame, _ = p.binarize(df, ids["train"])
    x, train_y = frame.loc[ids["train"]], y.loc[ids["train"]]
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(x, train_y)
    logistic = p.make_baselines(42)["LogisticRegression"].fit(x, train_y)
    comparisons = []
    for case in cases:
        row = frame.loc[[case["row_id"]]]
        row_values = row.iloc[0].to_numpy()
        path = []
        for vertex in tree.decision_path(row).indices:
            feature = tree.tree_.feature[vertex]
            if feature >= 0:
                value = row_values[feature]
                path.append(dict(attribute=frame.columns[feature], value=int(value),
                                 check="≤" if value <= tree.tree_.threshold[vertex] else ">",
                                 threshold=float(tree.tree_.threshold[vertex])))
        terms = row_values * logistic.coef_[0]
        order = np.argsort(-np.abs(terms), kind="stable")[:3]
        comparisons.append(dict(row_id=case["row_id"], tree_prediction=CLASSES[tree.predict(row)[0]],
                                tree_path=path, logistic_prediction=CLASSES[logistic.predict(row)[0]],
                                logistic_intercept=float(logistic.intercept_[0]),
                                logistic_terms=[dict(attribute=frame.columns[j], contribution=float(terms[j]))
                                                for j in order]))
    p.save_json(out / filename, comparisons)
    return comparisons


def run(extended=True):
    torch.set_num_threads(1)
    verify_toy_context()
    out = p.ROOT / "outputs"
    out.mkdir(exist_ok=True)
    verify_handoff().to_csv(out / "audit.csv", index=False)
    cases = collect_explanations(out)
    baseline_explanations(out, cases)
    if extended:
        validation_experiments(out)


if __name__ == "__main__":
    run()
