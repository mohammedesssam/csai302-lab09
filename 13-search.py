"""Exact cosine k-NN and a simplified HNSW index, both implemented here."""

import heapq
import math
import random

import numpy as np


def normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def normalize_vector(vector):
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def exact_knn(data, query, k):
    if k <= 0 or len(data) == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)
    scores = data @ normalize_vector(query)
    k = min(k, len(data))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return top, scores[top]


class HNSWIndex:
    def __init__(self, dim, M=16, ef_construction=100, seed=0):
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = int(dim)
        self.M = int(M)
        self.M0 = 2 * self.M
        self.ef_construction = int(ef_construction)
        self.rng = random.Random(seed)
        self.level_mult = 1.0 / math.log(self.M)
        self.vectors = np.zeros((0, self.dim), dtype=np.float32)
        self.ids = []
        self.levels = []
        self.links = []
        self.entry_point = None
        self.max_level = -1
        self.distance_count = 0

    def __len__(self):
        return len(self.ids)

    def _random_level(self):
        return int(-math.log(max(self.rng.random(), 1e-12)) * self.level_mult)

    def _similarity(self, query, node):
        self.distance_count += 1
        return float(self.vectors[node] @ query)

    def _greedy(self, query, entry, layer):
        best = entry
        best_sim = self._similarity(query, best)
        improved = True
        while improved:
            improved = False
            for neighbour in self.links[best].get(layer, []):
                sim = self._similarity(query, neighbour)
                if sim > best_sim:
                    best, best_sim = neighbour, sim
                    improved = True
        return best

    def _search_layer(self, query, entry_points, ef, layer):
        visited = set(entry_points)
        candidates = []
        results = []
        for node in entry_points:
            sim = self._similarity(query, node)
            heapq.heappush(candidates, (-sim, node))
            heapq.heappush(results, (sim, node))
        while candidates:
            neg_sim, node = heapq.heappop(candidates)
            sim = -neg_sim
            if len(results) >= ef and sim < results[0][0]:
                break
            for neighbour in self.links[node].get(layer, []):
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                neighbour_sim = self._similarity(query, neighbour)
                if len(results) < ef or neighbour_sim > results[0][0]:
                    heapq.heappush(candidates, (-neighbour_sim, neighbour))
                    heapq.heappush(results, (neighbour_sim, neighbour))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted(results, key=lambda pair: (-pair[0], pair[1]))

    def _prune(self, node, layer):
        limit = self.M0 if layer == 0 else self.M
        neighbours = self.links[node][layer]
        if len(neighbours) <= limit:
            return
        scored = [(float(self.vectors[node] @ self.vectors[n]), n) for n in neighbours]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        self.links[node][layer] = [n for _, n in scored[:limit]]

    def add(self, vector, item_id=None):
        vector = normalize_vector(vector)
        if vector.shape[0] != self.dim:
            raise ValueError("vector dimension does not match the index")
        node = len(self.ids)
        self.ids.append(node if item_id is None else item_id)
        if node == 0:
            self.vectors = vector.reshape(1, -1).astype(np.float32)
        else:
            self.vectors = np.vstack([self.vectors, vector.astype(np.float32)])
        level = self._random_level()
        self.levels.append(level)
        self.links.append({layer: [] for layer in range(level + 1)})
        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return node
        entry = self.entry_point
        for layer in range(self.max_level, level, -1):
            entry = self._greedy(vector, entry, layer)
        entry_points = [entry]
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(vector, entry_points, self.ef_construction, layer)
            for _, neighbour in found[: self.M]:
                self.links[node][layer].append(neighbour)
                self.links[neighbour].setdefault(layer, []).append(node)
                self._prune(neighbour, layer)
            entry_points = [n for _, n in found] or entry_points
        if level > self.max_level:
            self.max_level = level
            self.entry_point = node
        return node

    def build(self, vectors, ids=None):
        for position, vector in enumerate(vectors):
            self.add(vector, None if ids is None else ids[position])
        return self

    def search(self, query, k, ef=50, trace=False):
        if len(self.ids) == 0:
            return [], [], {}
        k = min(k, len(self.ids))
        ef = max(ef, k)
        query = normalize_vector(query)
        entry = self.entry_point
        info = {"entry_point": self.ids[entry], "levels": self.max_level, "layers": []}
        for layer in range(self.max_level, 0, -1):
            moved = self._greedy(query, entry, layer)
            info["layers"].append({"layer": layer, "entered": self.ids[entry], "left": self.ids[moved]})
            entry = moved
        found = self._search_layer(query, [entry], ef, 0)
        best = found[:k]
        if trace:
            info["ef"] = ef
            info["layer0_candidates"] = [self.ids[n] for _, n in found]
            info["final"] = [self.ids[n] for _, n in best]
            info["distance_count"] = self.distance_count
        ids = [self.ids[n] for _, n in best]
        scores = [float(s) for s, _ in best]
        return ids, scores, info
