# KnowledgeLens — semantic search and RAG over the CSAI302 lab guides

A command-line application that indexes the Markdown guides of Labs 02–08, retrieves passages with
exact cosine k-NN or a simplified HNSW index, builds a cited prompt and returns an extractive
answer with citations. It abstains when the retrieved passages do not meet the evidence rule.

Everything the assignment requires to be implemented in the submission (exact search, the HNSW
graph and its traversal, chunking, retrieval, prompt construction, the evidence rule) is written
here with NumPy and the Python standard library. No FAISS, hnswlib, vector database or RAG
framework is used. There is no language-model dependency: the answer generator is extractive, so
every sentence in an answer comes from a retrieved passage.

## Files

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point: question, search method, k, chunk size, overlap, evidence rule, debug and inspection modes |
| `chunking.py` | Markdown-aware chunking with configurable size and overlap; keeps chunk id, source path and heading |
| `embedding.py` | TF-IDF embedder fitted on the passages; the same vectorizer embeds questions |
| `search.py` | Exact cosine k-NN and the simplified HNSW index (M, ef, fixed seed, trace support) |
| `rag.py` | Retrieval, prompt construction, evidence rule, extractive answers with citations |
| `benchmark.py` | Vector search experiment: exact vs HNSW at ef = 10 and ef = 50 |
| `evaluate_rag.py` | Runs the five RAG cases, the k comparison and the chunk-size comparison |
| `rag_questions.json` | The five questions with their expected sources or unsupported flag |
| `test_search.py` | Executable tests for exact ranking, HNSW results, chunking, citations and abstention |
| `benchmark_output.txt`, `evaluation_output.txt` | Raw output of the two runs quoted in `REPORT.md` |
| `data/guides/` | The document collection (Lab 02–08 Markdown guides) |
| `REPORT.md` | Design, benchmark table, HNSW trace, five RAG cases, comparisons and limitations |

## Requirements

Python 3.10 or newer and NumPy:

```
pip install -r requirements.txt
```

## Document collection

The guides come from the course repository
`https://github.com/7ossam-amir/csai302-course`. Copies of the seven guides are included under
`data/guides/`, so nothing has to be downloaded to reproduce the results. Those guides are course
material from that repository, included unchanged so the code runs offline. To fetch them again:

```
mkdir -p data/guides
for n in 02 03 04 05 06 07 08; do
  curl -sSfL "https://raw.githubusercontent.com/7ossam-amir/csai302-course/main/labs/lab$n/README.md" \
    -o "data/guides/lab$n.md"
done
```

## Run the application

```
python main.py "What are the two write-ahead logging rules?"
python main.py "How does ARIES decide where redo starts?" --method hnsw --k 5
python main.py "What is the commit point of a checkpoint?" --inspect
```

Options:

| Option | Meaning | Default |
|---|---|---|
| `--method` | `exact` or `hnsw` | `exact` |
| `--k` | number of passages retrieved | 5 |
| `--chunk-size` | chunk size in words | 100 |
| `--overlap` | overlap in words | 20 |
| `--min-score` | minimum cosine similarity for the evidence rule | 0.15 |
| `--min-terms` | minimum number of shared query terms | 2 |
| `--hnsw-ef` | HNSW search width | 50 |
| `--debug` | print the complete prompt before the answer | off |
| `--inspect` | print method, ranked retrieval, prompt, answer and citations | off |

The evidence rule is documented in `REPORT.md`: a passage qualifies when its similarity reaches
`--min-score`, it shares at least `--min-terms` distinct question terms, and those terms cover at
least 40% of the question's known terms; a question whose terms are mostly absent from the notes is
rejected before retrieval.

## Run the experiments and the tests

```
python benchmark.py
python evaluate_rag.py
python test_search.py
```

`benchmark.py` prints the recall/time table and one HNSW query trace. `evaluate_rag.py` prints the
five RAG cases, the k = 2 vs k = 5 comparison and the two chunking configurations. `test_search.py`
runs eleven tests and prints `OK` when they pass.
