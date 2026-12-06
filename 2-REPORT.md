# KnowledgeLens — Lab 09 report

## 1. Design choices

**Document collection.** The seven Markdown guides of Labs 02–08 from the course repository
(`data/guides/lab02.md` … `lab08.md`). Code blocks are removed before chunking, table rows become
one sentence per row, and section headings are kept as chunk metadata.

**Chunking.** `chunking.py` splits each guide at Markdown headings, then cuts the section body into
windows of `chunk_size` words with `overlap` words of overlap. Each chunk carries a unique id
(`lab08#12`), the source path and its heading. Empty windows are never indexed; an overlap that is
not smaller than the chunk size raises `ValueError`.

**Embeddings.** A TF-IDF vectorizer is fitted on the passages (1,973 terms with the default
stop-word list) and the same vectorizer embeds questions, so a passage and a question live in the
same space. Vectors are L2-normalized and similarity is the dot product, which equals cosine
similarity. A question with no known term embeds to the zero vector and is rejected before search.
TF-IDF was chosen over a neural model because it needs no download, is identical on every machine,
and keeps the experiment reproducible; the cost is that synonyms that share no word are missed.

**Exact search.** `search.exact_knn` compares the query with every stored vector with one NumPy
matrix product, keeps the top k with `argpartition` and returns them ordered by score. It is the
ground truth for recall.

**HNSW.** `search.HNSWIndex` assigns each inserted vector a random maximum level drawn from the
geometric distribution with `level_mult = 1 / ln(M)` using a fixed seed, keeps every vector at layer
0, and links a new vector to the M nearest candidates found at each of its layers (the construction
search uses `ef_construction`). Neighbour lists are capped at M at upper layers and 2M at layer 0,
pruning the farthest links. A query descends greedily from the entry point through the upper layers,
then runs a best-first search on layer 0 with a visited set, a candidate heap and a result heap of
width `ef`. `M` and `ef` are configurable, results are distinct, and `search(..., trace=True)`
returns the entry point, the layer transitions and the final candidates for inspection.

**RAG pipeline.** `rag.RagPipeline` chunks the guides, embeds the passage text, and retrieves the
top k chunks with either method; a small bonus (0.05) for a chunk whose section heading names the
question's terms breaks near-ties toward the section that is about the question. `build_prompt` numbers the passages, states that the answer must come only from
them, asks for bracketed citations and instructs the model to say the notes do not cover the
question when they do not. The generator is extractive: the best sentence windows of the highest
ranked passages are returned with the number of the passage they came from, so every citation
resolves to a real retrieved chunk.

**Evidence rule.** A question is answered only when (a) at least half of its content terms exist in
the notes' vocabulary, (b) the best passage reaches `min_score`, (c) it shares at least `min_terms`
distinct question terms, (d) those terms cover at least 40% of the question's known terms, and
(e) at least one of the shared terms is a distinctive (above the 75th percentile of IDF) term, so a
passage cannot qualify on common words alone.
Otherwise the application answers "The course notes do not cover this question." A similarity
threshold alone is not treated as proof: the shared-term conditions must hold as well, and every
sentence in the answer is quoted from a cited chunk.

## 2. Vector search experiment

`python benchmark.py`: 1,000 random L2-normalized 32-dimensional vectors and 10 query vectors
(fixed seeds), k = 10, M = 16, `ef_construction` = 100. HNSW build took 0.75 s and produced 4
layers.

| Method | Mean recall@10 | Mean query time (ms) | Distance computations / query |
|---|---|---|---|
| exact | 1.000 | 0.018 | 1,000 |
| HNSW ef=10 | 0.840 | 0.245 | 262 |
| HNSW ef=50 | 1.000 | 0.636 | 641 |

**Interpretation.** Raising `ef` from 10 to 50 buys the missing 16% of the true neighbours and
costs 2.4× more distance computations (262 → 641), still well below the 1,000 comparisons of exact
search. On 1,000 random vectors exact search is already cheap, and the wall-clock column shows the
implementation effect the lab warns about: this HNSW is a Python loop over a graph, so it spends
more time per query than one NumPy matrix product even though it computes far fewer distances. The
distance column is the hardware-independent measure, and it is the one that would keep favouring
HNSW as the collection grows, because exact search grows linearly with n while HNSW grows roughly
with log n.

### HNSW query trace (ef = 50)

```
entry point: 402 (top layer 3)
layer 3: entered at 402, left at 402
layer 2: entered at 402, left at 993
layer 1: entered at 993, left at 656
layer 0 candidates visited: 50
final identifiers: [424, 261, 729, 672, 656, 211, 536, 170, 459, 718]
scores: [0.5980, 0.4903, 0.4605, 0.4309, 0.4123, 0.4104, 0.3919, 0.3916, 0.3875, 0.3855]
```

The search starts at node 402 on layer 3, cannot improve there, moves to 993 on layer 2 and to 656
on layer 1, then explores a candidate list of 50 nodes on layer 0 and returns its ten best.

## 3. RAG evaluation

`python evaluate_rag.py`, exact search, k = 5, chunks of 100 words with 20 words of overlap. The
full answers are in `evaluation_output.txt`; they are shortened here.

| Case | Type | Question | Top sources (score) | Answer (shortened) | Citations | Evidence check |
|---|---|---|---|---|---|---|
| q1 | direct factual | What are the two write-ahead logging rules that make the log sufficient for recovery? | lab08 (0.266), lab08 (0.238), lab04 (0.120) | "Two rules make the log sufficient: 1. Log before data (undo rule)." … | lab08 | supported |
| q2 | paraphrased | How does the buffer manager decide it is safe to write a dirty page to disk? | lab02 (0.256), lab08 (0.255), lab08 (0.231) | "MiniARIES.crash() keeps exactly what a real disk would keep: Survives: Lost." | lab08 | supported, but the quoted sentence is a table fragment (see 4) |
| q3 | two passages | How do Lab 2's buffer pool replacement policies and Lab 8's recovery rules both decide when a dirty page is written to disk? | lab02 (0.278), lab08 (0.222), lab08 (0.213) | "Lab 8 asks what "committed" means when power fails: a committed change must survive, and an uncommitted change must disappear, even if the buffer pool held some pages and the disk held others." | lab08 | partially supported: both sources were retrieved, only lab08 was cited |
| q4 | unrelated | What is the boiling point of water at high altitude? | lab04 (0.272), lab08 (0.138), lab04 (0.131) | The course notes do not cover this question. | – | abstained, correct |
| q5 | misleading premise | Why does the course recommend turning off the write-ahead log before a checkpoint to make recovery faster? | lab08 (0.231), lab08 (0.217), lab08 (0.207) | "Then run a checkpoint experiment and write a disaster recovery plan for the system described in the assignment." … | lab08 | answered despite an unsupported premise (see 4) |

**k comparison for q3** (exact search, chunks 100/20):

| k | Top sources | Citations | Evidence check |
|---|---|---|---|
| 2 | lab02, lab08 | lab02, lab08 | supported |
| 5 | lab02, lab08, lab08 | lab08 | partially supported |

**Chunk-size comparison for q3** (exact search, k = 5):

| Chunk size / overlap | Chunks | Top sources | Citations | Evidence check |
|---|---|---|---|---|
| 100 / 20 | 173 | lab02, lab08, lab08 | lab08 | partially supported |
| 200 / 40 | 108 | lab02, lab08, lab08 | lab08 | partially supported |

Smaller chunks put the specific passage that mentions the buffer pool first and produced the better
answer; doubling the chunk size halves the number of chunks but dilutes each one, and the retrieved
sources stayed the same. With k = 2 the answer drew on both required sources, while k = 5 added
more passages but the extractive generator kept only the best-matching window, so more context did
not by itself produce a better citation set.

## 4. Failure analysis and limitations

**q5, an unsupported premise that the system does not catch.** The question assumes the course
recommends turning off the write-ahead log, which it does not. The evidence rule only measures
similarity and term overlap, so it accepts the WAL passages and the extractive generator returns
real sentences that never address the false premise. Detecting this would need an entailment or
contradiction check between question and passage, which an offline extractive pipeline cannot do.
This is the clearest limitation the evaluation reveals.

**Table fragments as answers (q2).** The guides contain tables; the chunker turns each row into a
sentence, and the sentence scorer sometimes prefers such a row over a prose sentence. The citation
is still valid (the sentence is in the cited chunk), but the answer reads poorly. Ranking sentences
by term coverage and preferring prose would fix it.

**Paraphrase recall.** TF-IDF matches words, not meaning: the paraphrased question worked because
"buffer manager", "dirty page" and "disk" appear in the notes, but a paraphrase with none of the
original vocabulary would embed to a near-zero vector and be rejected by the coverage rule.

**Cost of the Python HNSW.** As the benchmark shows, fewer distance computations did not translate
into lower wall-clock time at 1,000 vectors.

## 5. Key invariants and simplifications

Invariants checked by `test_search.py`:

- exact search returns the true top k in score order;
- HNSW returns k distinct identifiers and reaches at least 0.8 mean recall@10 at ef = 50 on 300
  vectors, and a larger ef does not reduce the recall of a query by more than two neighbours;
- chunk ids are unique, no chunk is empty, windows respect the size and the overlap, and an overlap
  as large as the chunk size is rejected;
- every citation in an answer resolves to a retrieved chunk and appears as `[n]` in the answer;
- the prompt contains every retrieved passage and the question;
- unrelated questions, questions outside the notes' vocabulary, and an unreachable `min_score`
  all abstain with no citations.

Simplifications: one process, no persistence, no deletes, no IVF index, no neural embeddings and no
language-model generation (the answer is extractive), English tokenization only, and HNSW neighbour
selection is the simple nearest-M rule with no diversity heuristic or layer-0 reconnection pass.

## 6. Test evidence

```
$ python test_search.py
Ran 11 tests in 0.345s
OK
```

The eleven tests cover exact ranking, HNSW recall and distinctness, the effect of ef, chunking
(no empty chunks, unique ids, window size and overlap, invalid overlap), citation validity, prompt
content, abstention on an unrelated question, abstention at a strict threshold, and the HNSW-backed
pipeline.
