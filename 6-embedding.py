"""TF-IDF embeddings: the same vectorizer is used for passages and questions."""

import re

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = set(
    """a an the of to in on for and or is are was were be been being it its this that these
    those with by as at from into than then which who what when where how why does do did can
    could should would may might must not no if but we you they he she them their our your i
    also such only more most other some any each there here about over under between
    why how what when where which who whom whose does doing done recommend course notes make makes
    made turn turning off before after faster slower use used using need needs give gives explain
    describe tell show shows say says said way ways thing things""".split()
)


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class TfidfEmbedder:
    def __init__(self, min_df=1, max_terms=8000):
        self.min_df = min_df
        self.max_terms = max_terms
        self.terms = []
        self.index = {}
        self.idf = np.zeros(0, dtype=np.float32)

    def fit(self, texts):
        df = {}
        for text in texts:
            for term in set(tokenize(text)):
                df[term] = df.get(term, 0) + 1
        terms = [t for t, c in df.items() if c >= self.min_df]
        terms.sort()
        if len(terms) > self.max_terms:
            terms = sorted(sorted(terms, key=lambda t: -df[t])[: self.max_terms])
        self.terms = terms
        self.index = {t: i for i, t in enumerate(terms)}
        n = max(len(texts), 1)
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1.0 for t in terms], dtype=np.float32)
        return self

    def transform(self, text):
        vec = np.zeros(len(self.terms), dtype=np.float32)
        counts = {}
        for term in tokenize(text):
            i = self.index.get(term)
            if i is not None:
                counts[i] = counts.get(i, 0) + 1
        for i, c in counts.items():
            vec[i] = (1.0 + np.log(c)) * self.idf[i]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def transform_many(self, texts):
        if not texts:
            return np.zeros((0, len(self.terms)), dtype=np.float32)
        return np.vstack([self.transform(t) for t in texts])

    def shared_terms(self, question, text):
        return set(tokenize(question)) & set(tokenize(text))

    @property
    def dim(self):
        return len(self.terms)
