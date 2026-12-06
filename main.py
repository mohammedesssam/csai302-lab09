"""Command-line question answering over the CSAI302 lab guides."""

import argparse

from rag import RagPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Ask a question about the CSAI302 lab guides")
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("--method", choices=("exact", "hnsw"), default="exact")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0.15)
    parser.add_argument("--min-terms", type=int, default=2)
    parser.add_argument("--guides", default="data/guides")
    parser.add_argument("--hnsw-ef", type=int, default=50)
    parser.add_argument("--debug", action="store_true", help="print the full prompt")
    parser.add_argument("--inspect", action="store_true", help="print retrieval, prompt, answer and citations")
    return parser.parse_args()


def main():
    args = parse_args()
    pipeline = RagPipeline(args.guides, chunk_size=args.chunk_size, overlap=args.overlap,
                           method=args.method, k=args.k, min_score=args.min_score,
                           min_terms=args.min_terms, hnsw_ef=args.hnsw_ef).build()
    result = pipeline.answer(args.question)
    if args.inspect:
        print(f"method: {result['method']}  k: {result['k']}  chunks: {len(pipeline.chunks)}")
        print("ranked retrieval:")
        for hit in result["hits"]:
            print(f"  [{hit['rank']}] {hit['score']:.3f} {hit['source']} {hit['id']} ({hit['heading']})")
        print("prompt:")
        print(result["prompt"])
        print("answer:")
        print(result["answer"])
        print(f"citations: {result['citations']}")
        print(f"evidence rule: {result['reason']}")
        return
    if args.debug:
        print(result["prompt"])
        print()
    print(result["answer"])
    if result["citations"]:
        print()
        for rank in result["citations"]:
            hit = next(h for h in result["hits"] if h["rank"] == rank)
            print(f"[{rank}] {hit['source']} ({hit['heading']})")


if __name__ == "__main__":
    main()
