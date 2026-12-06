"""Run the five RAG cases, the k comparison and the chunk-size comparison."""

import json
import os

from rag import RagPipeline

QUESTIONS = "rag_questions.json"


def load_cases(path=QUESTIONS):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def short(path):
    return os.path.basename(path)


def run_case(pipeline, case, k=None):
    result = pipeline.answer(case["question"], k=k)
    sources = [short(hit["source"]) for hit in result["hits"]]
    cited = []
    for rank in result["citations"]:
        hit = next(h for h in result["hits"] if h["rank"] == rank)
        cited.append(short(hit["source"]))
    expected = set(case["expected_sources"])
    if result["abstained"]:
        check = "abstained (correct)" if case["expect_abstain"] else "abstained (miss)"
    elif case["expect_abstain"]:
        check = "answered despite unsupported premise"
    elif expected and expected <= set(cited):
        check = "supported"
    elif expected and expected & set(sources):
        check = "partially supported"
    else:
        check = "unsupported"
    return result, sources, cited, check


def print_table(cases, results):
    print("| Case | Type | Question | Top sources (score) | Answer | Citations | Evidence check |")
    print("|---|---|---|---|---|---|---|")
    for case, (result, sources, cited, check) in zip(cases, results):
        top = ", ".join(f"{short(h['source'])} ({h['score']:.3f})" for h in result["hits"][:3])
        answer = result["answer"].replace("|", "/")
        if len(answer) > 220:
            answer = answer[:217] + "..."
        print(f"| {case['id']} | {case['type']} | {case['question']} | {top} | {answer} | "
              f"{', '.join(cited) if cited else '-'} | {check} |")


def main():
    cases = load_cases()
    pipeline = RagPipeline(method="exact", k=5).build()
    print(f"chunks indexed: {len(pipeline.chunks)}, vocabulary: {pipeline.embedder.dim}, "
          f"chunk size: {pipeline.chunk_size}, overlap: {pipeline.overlap}, "
          f"min score: {pipeline.min_score}, min shared terms: {pipeline.min_terms}")
    print()
    results = [run_case(pipeline, case) for case in cases]
    print_table(cases, results)

    multi = next(case for case in cases if case["id"] == "q3")
    print()
    print("k comparison for q3 (exact search, chunks 100/20):")
    print("| k | Top sources | Citations | Evidence check |")
    print("|---|---|---|---|")
    for k in (2, 5):
        result, sources, cited, check = run_case(pipeline, multi, k=k)
        print(f"| {k} | {', '.join(sources[:3])} | {', '.join(cited) if cited else '-'} | {check} |")

    print()
    print("chunk-size comparison for q3 (exact search, k=5):")
    print("| Chunk size / overlap | Chunks | Top sources | Citations | Evidence check |")
    print("|---|---|---|---|---|")
    for size, overlap in ((100, 20), (200, 40)):
        other = RagPipeline(method="exact", k=5, chunk_size=size, overlap=overlap).build()
        result, sources, cited, check = run_case(other, multi)
        print(f"| {size} / {overlap} | {len(other.chunks)} | {', '.join(sources[:3])} | "
              f"{', '.join(cited) if cited else '-'} | {check} |")


if __name__ == "__main__":
    main()
