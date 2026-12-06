"""Vector search experiment: exact k-NN against HNSW at two ef values."""

import time

import numpy as np

from search import HNSWIndex, exact_knn, normalize_rows

N_VECTORS = 1000
DIM = 32
N_QUERIES = 10
K = 10
M = 16
EF_CONSTRUCTION = 100
SEED = 0


def make_vectors(count, dim, seed=0):
    rng = np.random.default_rng(seed)
    return normalize_rows(rng.normal(size=(count, dim)))


def timed_exact(data, queries, k):
    results = []
    times = []
    for query in queries:
        start = time.perf_counter()
        ids, _ = exact_knn(data, query, k)
        times.append((time.perf_counter() - start) * 1000.0)
        results.append(set(int(i) for i in ids))
    return results, times


def timed_hnsw(index, queries, k, ef):
    results = []
    times = []
    distances = []
    for query in queries:
        before = index.distance_count
        start = time.perf_counter()
        ids, _, _ = index.search(query, k, ef=ef)
        times.append((time.perf_counter() - start) * 1000.0)
        distances.append(index.distance_count - before)
        results.append(set(int(i) for i in ids))
    return results, times, distances


def recall(found, truth):
    return len(found & truth) / len(truth)


def main():
    data = make_vectors(N_VECTORS, DIM, seed=SEED)
    queries = make_vectors(N_QUERIES, DIM, seed=SEED + 1)

    truth, exact_times = timed_exact(data, queries, K)

    index = HNSWIndex(DIM, M=M, ef_construction=EF_CONSTRUCTION, seed=SEED)
    build_start = time.perf_counter()
    index.build(data)
    build_seconds = time.perf_counter() - build_start

    rows = [("exact", 1.0, float(np.mean(exact_times)), float(N_VECTORS))]
    for ef in (10, 50):
        found, times, distances = timed_hnsw(index, queries, K, ef)
        rows.append((f"HNSW ef={ef}", float(np.mean([recall(f, t) for f, t in zip(found, truth)])),
                     float(np.mean(times)), float(np.mean(distances))))

    print(f"vectors: {N_VECTORS}, dim: {DIM}, queries: {N_QUERIES}, k: {K}, M: {M}, "
          f"ef_construction: {EF_CONSTRUCTION}, seed: {SEED}")
    print(f"HNSW build time: {build_seconds:.2f} s, layers: {index.max_level + 1}")
    print()
    print("| Method | Mean recall@10 | Mean query time (ms) | Distance computations / query |")
    print("|---|---|---|---|")
    for name, rec, ms, dist in rows:
        print(f"| {name} | {rec:.3f} | {ms:.3f} | {dist:.0f} |")
    print()
    ids, scores, info = index.search(queries[0], K, ef=50, trace=True)
    print("Trace of one HNSW query (ef=50):")
    print(f"  entry point: {info['entry_point']} (top layer {info['levels']})")
    for step in info["layers"]:
        print(f"  layer {step['layer']}: entered at {step['entered']}, left at {step['left']}")
    print(f"  layer 0 candidates visited: {len(info['layer0_candidates'])}")
    print(f"  final identifiers: {info['final']}")
    print(f"  scores: {[round(s, 4) for s in scores]}")


if __name__ == "__main__":
    main()
