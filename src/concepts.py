"""Дизъюнктивные понятия и рёбра покрытия ограниченной решётки."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Concept:
    intent: tuple[int, ...]
    extent: np.ndarray

    @property
    def support(self):
        return float(self.extent.mean())


def enumerate_concepts(binary, k):
    """Перебираем интенты до k, сохраняя только замкнутые."""
    binary = np.asarray(binary, dtype=bool)
    supports = [set(np.flatnonzero(column)) for column in binary.T]
    result = []
    for size in range(1, k + 1):
        for intent in combinations(range(binary.shape[1]), size):
            objects = set().union(*(supports[index] for index in intent))
            if not objects:
                continue
            closed = tuple(index for index, support in enumerate(supports) if support <= objects)
            if closed != intent:
                continue
            extent = np.zeros(len(binary), dtype=bool)
            extent[list(objects)] = True
            result.append(Concept(intent, extent))
    return result


def covering_edges(concepts):
    """Покрытие в индуцированном порядке среди переданных понятий."""
    intents = [set(concept.intent) for concept in concepts]
    edges = []
    for i, small in enumerate(intents):
        for j, large in enumerate(intents):
            if small < large and (
                len(large) == len(small) + 1
                or not any(small < middle < large for middle in intents)
            ):
                edges.append((i, j))
    return edges


def conditional_probability(source, target):
    return float((source.extent & target.extent).sum() / source.extent.sum())
