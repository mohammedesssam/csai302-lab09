"""Retrieval, prompt construction, evidence rule and extractive answers."""

import re

import numpy as np

from chunking import load_chunks
from embedding import TfidfEmbedder, tokenize
from search import HNSWIndex, exact_knn, normalize_rows, normalize_vector

SYSTEM_LINES = [
    "You are a teaching assistant for CSAI302 Advanced Database Systems.",
    "Answer the question using only the numbered context passages below.",
    "Cite the passage numbers you use in square brackets, for example [1].",
    "If the passages do not contain the answer, reply: the course notes do not cover this question.",
]

ABSTAIN_TEXT = "The course notes do not cover this question."


class RagPipeline:
    def __init__(self, guides_dir="data/guides", chunk_size=100, overlap=20, method="exact",
                 k=5, min_score=0.15, min_terms=2, min_share=0.4, min_coverage=0.5,
                 hnsw_M=16, hnsw_ef=50, seed=0):
        if method not in ("exact", "hnsw"):
            raise ValueError("method must be 'exact' or 'hnsw'")
        if k <= 0:
            raise ValueError("k must be positive")
        self.guides_dir = guides_dir
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.method = method
        self.k = int(k)
        self.min_score = float(min_score)
        self.min_terms = int(min_terms)
        self.min_share = float(min_share)
        self.min_coverage = float(min_coverage)
        self.hnsw_M = int(hnsw_M)
        self.hnsw_ef = int(hnsw_ef)
        self.seed = int(seed)

    def build(self):
        self.chunks = load_chunks(self.guides_dir, self.chunk_size, self.overlap)
        self.texts = [c.text for c in self.chunks]
        self.embedder = TfidfEmbedder().fit(self.texts)
        self.matrix = normalize_rows(self.embedder.transform_many(self.texts))
        self.heading_terms = [set(tokenize(c.heading)) for c in self.chunks]
        self.index = None
        if self.method == "hnsw":
            self.index = HNSWIndex(self.embedder.dim, M=self.hnsw_M,
                                   ef_construction=max(100, self.hnsw_ef), seed=self.seed)
            self.index.build(self.matrix)
        return self

    def _hits(self, indices, scores):
        hits = []
        for rank, (i, score) in enumerate(zip(indices, scores), start=1):
            chunk = self.chunks[int(i)]
            hits.append({"rank": rank, "id": chunk.id, "source": chunk.source,
                         "heading": chunk.heading, "text": chunk.text, "score": float(score)})
        return hits

    def retrieve(self, question, k=None, method=None):
        k = self.k if k is None else int(k)
        method = self.method if method is None else method
        query = normalize_vector(self.embedder.transform(question))
        if not np.any(query):
            return []
        known = {t for t in tokenize(question) if t in self.embedder.index}
        denom = max(len(known), 1)
        if method == "hnsw":
            if self.index is None:
                raise ValueError("the pipeline was built with exact search")
            indices, scores, _ = self.index.search(query, max(k * 3, k), ef=self.hnsw_ef)
            indices = np.asarray(indices, dtype=int)
            scores = np.asarray(scores, dtype=np.float32)
        else:
            indices, scores = exact_knn(self.matrix, query, min(len(self.chunks), max(k * 3, k)))
        bonus = np.array([0.05 * len(known & heading) / denom for heading in self.heading_terms])
        total = scores + bonus[indices]
        order = np.argsort(-total, kind="stable")[:k]
        return self._hits(indices[order], scores[order])

    def build_prompt(self, question, hits):
        lines = list(SYSTEM_LINES)
        lines.append("")
        lines.append("Context:")
        if not hits:
            lines.append("(no passages retrieved)")
        for hit in hits:
            lines.append(f"[{hit['rank']}] {hit['source']} - {hit['heading']}")
            lines.append(hit["text"])
        lines.append("")
        lines.append(f"Question: {question}")
        lines.append("Answer:")
        return "\n".join(lines)

    def evidence(self, question, hits):
        terms = set(tokenize(question))
        if not terms:
            return False, "the question has no usable terms", []
        known = {term for term in terms if term in self.embedder.index}
        if not known:
            return False, "none of the question's terms appear in the course notes", []
        coverage = len(known) / len(terms)
        if coverage < self.min_coverage:
            return False, (f"only {len(known)} of {len(terms)} question terms appear in the notes "
                           f"(coverage {coverage:.2f} < {self.min_coverage:.2f})"), []
        needed = min(self.min_terms, len(known))
        cutoff = float(np.quantile(self.embedder.idf, 0.75))
        distinctive = {t for t in known if self.embedder.idf[self.embedder.index[t]] >= cutoff}
        qualifying = []
        for hit in hits:
            overlap = known & set(tokenize(hit["heading"] + " " + hit["text"]))
            share = len(overlap) / len(known)
            rare = overlap & distinctive
            if (hit["score"] >= self.min_score and len(overlap) >= needed
                    and share >= self.min_share and (rare or not distinctive)):
                qualifying.append((hit, len(overlap)))
        if not qualifying:
            best = max((h["score"] for h in hits), default=0.0)
            return False, (f"no passage reached the evidence rule (best score {best:.3f}, "
                           f"threshold {self.min_score:.2f}, at least {needed} shared terms "
                           f"covering {self.min_share:.0%} of the question's known terms)"), []
        return True, f"{len(qualifying)} passage(s) met the evidence rule", [h["rank"] for h, _ in qualifying]

    def _sentences(self, text):
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
        merged = []
        for part in parts:
            previous = merged[-1] if merged else ""
            short_list = bool(re.search(r"\b\d+\.$", previous)) and len(previous.split()) <= 12
            if merged and (short_list or previous.endswith(":")) and len(part.split()) >= 5:
                merged[-1] = f"{previous} {part}"
            else:
                merged.append(part)
        return [m for m in merged if len(m.split()) >= 6 and m[0].isupper() and not m.endswith(":")]

    def answer(self, question, k=None, method=None):
        hits = self.retrieve(question, k=k, method=method)
        ok, reason, qualifying = self.evidence(question, hits)
        query = normalize_vector(self.embedder.transform(question))
        result = {"question": question, "hits": hits, "method": method or self.method,
                  "k": self.k if k is None else int(k), "citations": [], "supported": ok,
                  "reason": reason}
        if not ok:
            result["answer"] = ABSTAIN_TEXT
            result["abstained"] = True
            result["prompt"] = self.build_prompt(question, hits)
            return result
        terms = set(tokenize(question))
        known = {term for term in terms if term in self.embedder.index}
        scored = []
        for hit in [h for h in hits if h["rank"] in qualifying][:3]:
            sentences = self._sentences(hit["text"])
            windows = [" ".join(sentences[i:i + 2]) for i in range(len(sentences))]
            for window in windows:
                vector = normalize_vector(self.embedder.transform(window))
                cosine = float(vector @ query) if np.any(vector) else 0.0
                if cosine <= 0 or not (known & set(tokenize(window))):
                    continue
                scored.append((cosine, hit["rank"], window))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = []
        if scored:
            chosen.append(scored[0])
            for candidate in scored[1:]:
                if candidate[0] < 0.5 * scored[0][0]:
                    break
                if candidate[1] != chosen[0][1]:
                    chosen.append(candidate)
                    break
            if len(chosen) == 1 and len(scored) > 1 and scored[1][0] >= 0.5 * scored[0][0]:
                chosen.append(scored[1])
        if not chosen:
            top = hits[0]
            quote = " ".join(top["text"].split()[:40])
            result["answer"] = f"{quote} [{top['rank']}]"
            result["citations"] = [top["rank"]]
            result["abstained"] = False
            result["reason"] = "no sentence matched directly; the top passage is quoted"
            result["prompt"] = self.build_prompt(question, hits)
            return result
        result["answer"] = " ".join(f"{sentence} [{rank}]" for _, rank, sentence in chosen)
        result["citations"] = sorted({rank for _, rank, _ in chosen})
        result["abstained"] = False
        result["prompt"] = self.build_prompt(question, hits)
        return result
