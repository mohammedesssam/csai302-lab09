"""Executable tests for exact search, HNSW, chunking, citations and abstention."""

import os
import unittest

import numpy as np

from chunking import chunk_document, load_chunks
from rag import ABSTAIN_TEXT, RagPipeline
from search import HNSWIndex, exact_knn, normalize_rows

GUIDES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guides")


class ExactSearchTests(unittest.TestCase):
    def test_ranking_matches_brute_force(self):
        rng = np.random.default_rng(3)
        data = normalize_rows(rng.normal(size=(80, 16)))
        query = rng.normal(size=16)
        ids, scores = exact_knn(data, query, 5)
        expected = np.argsort(-(data @ (query / np.linalg.norm(query))))[:5]
        self.assertEqual(list(map(int, ids)), list(map(int, expected)))
        self.assertTrue(all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)))


class HnswTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.data = normalize_rows(rng.normal(size=(300, 24)))
        self.index = HNSWIndex(24, M=16, ef_construction=100, seed=0).build(self.data)

    def test_results_are_distinct_and_reach_high_recall(self):
        rng = np.random.default_rng(11)
        recalls = []
        for _ in range(5):
            query = rng.normal(size=24)
            truth, _ = exact_knn(self.data, query, 10)
            ids, _, _ = self.index.search(query, 10, ef=50)
            self.assertEqual(len(ids), len(set(ids)))
            recalls.append(len(set(ids) & set(map(int, truth))) / 10)
        self.assertGreaterEqual(float(np.mean(recalls)), 0.8)

    def test_more_ef_never_lowers_recall_much(self):
        query = np.random.default_rng(13).normal(size=24)
        truth, _ = exact_knn(self.data, query, 10)
        low, _, _ = self.index.search(query, 10, ef=10)
        high, _, _ = self.index.search(query, 10, ef=50)
        self.assertLessEqual(len(set(low) & set(map(int, truth))),
                             len(set(high) & set(map(int, truth))) + 2)


class ChunkingTests(unittest.TestCase):
    def test_no_empty_chunks_and_unique_ids(self):
        chunks = load_chunks(GUIDES, 100, 20)
        self.assertGreater(len(chunks), 50)
        self.assertEqual(len(chunks), len({c.id for c in chunks}))
        for chunk in chunks:
            self.assertTrue(chunk.text.strip())
            self.assertTrue(any(ch.isalnum() for ch in chunk.text))
            self.assertTrue(chunk.source.endswith(".md"))

    def test_windows_respect_size_and_overlap(self):
        text = "# Heading\n" + " ".join(f"word{i}" for i in range(250))
        chunks = chunk_document(text, "sample.md", chunk_size=50, overlap=10)
        self.assertEqual(len(chunks), 6)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text.split()), 50)
        first = chunks[0].text.split()
        second = chunks[1].text.split()
        self.assertEqual(first[-10:], second[:10])

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            chunk_document("# H\nsome text here", "x.md", chunk_size=10, overlap=10)


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline(GUIDES, method="exact", k=5).build()

    def test_citations_resolve_to_retrieved_chunks(self):
        result = self.pipeline.answer("What are the two write-ahead logging rules?")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["citations"])
        ranks = {hit["rank"] for hit in result["hits"]}
        for rank in result["citations"]:
            self.assertIn(rank, ranks)
            self.assertIn(f"[{rank}]", result["answer"])

    def test_prompt_contains_every_retrieved_passage(self):
        result = self.pipeline.answer("How does ARIES redo work?")
        for hit in result["hits"]:
            self.assertIn(f"[{hit['rank']}] {hit['source']}", result["prompt"])
        self.assertIn("Question:", result["prompt"])

    def test_unrelated_question_abstains(self):
        result = self.pipeline.answer("What is the boiling point of water at high altitude?")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["answer"], ABSTAIN_TEXT)
        self.assertEqual(result["citations"], [])

    def test_strict_threshold_abstains(self):
        strict = RagPipeline(GUIDES, method="exact", k=5, min_score=0.9).build()
        result = strict.answer("What are the two write-ahead logging rules?")
        self.assertTrue(result["abstained"])

    def test_hnsw_pipeline_answers(self):
        pipeline = RagPipeline(GUIDES, method="hnsw", k=5).build()
        result = pipeline.answer("What is a page LSN?")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["citations"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
