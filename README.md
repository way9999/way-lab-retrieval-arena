# Retrieval Arena

Status: thirteenth iteration fixes CLI crashes on JSON decoder nesting exhaustion for supplied catalogs, judgments and hash manifests. Retrieval algorithms, provisional labels and top-10 union coverage are unchanged. Standalone synthetic fixtures, independent arithmetic oracles and the TF-IDF tie fix are retained. Python 3.10+, standard library only. MIT licensed. Relevance assignments remain provisional assistant judgments, **not independent human gold**.

## Quick start

Copy this directory anywhere. It needs no private data or neighboring modules.

```console
python selfcheck.py
python -m py_compile project.py selfcheck.py
python project.py search "browser automation CLI"
python project.py search "persistent SQLite" --algorithm tfidf --limit 5
python project.py evaluate --output evaluation.json
```

Defaults use the four-entry **synthetic** `example_catalog.json` and two synthetic queries in `example_judgments.json`. These fixtures test mechanics, not real relevance or demand. Selfchecks exercise them through an isolated CLI, including caller-supplied inputs.

For your own repository catalog:

```console
python project.py search "your query" --catalog catalog.json
python project.py evaluate --catalog catalog.json --judgments judgments.json --hashes input_hashes.json --output evaluation.json
```

`--hashes` is optional: a JSON object mapping filenames relative to the catalog directory to expected SHA-256 digests. All entries are verified; the catalog must be listed. Mismatch and path escape are errors. No network, installation, API keys, external models or code execution from input text.

## Input and API

Catalog: JSON array of objects with unique `id` (nonempty string or integer, not boolean), optional string `full_name`, nullable string `description`, nullable string-array `topics`, nullable string `language`. See the synthetic example. Retrieval uses the repository basename, description, topics and language without field weights. Owner, popularity, discovery queries, source review labels and URLs are not indexed. Returned documents retain user-supplied fields; redact your inputs before sharing outputs.

Judgments: an object with `status` and nonempty `queries`. Each query has unique `id`, `split` (`development` or `held_out`), nonempty `text`, an intent, and `labels`. Each label has document `id`, integer `grade` (0 unrelated, 1 partial, 2 directly relevant), an exact nonempty description `quote` and a nonempty `reason`. Both splits and at least one positive label per query are required. Quotation validation proves provenance, not relevance. The tool does not produce relevance truth.

```python
from project import tokenize, rank, evaluate, Index

hits = rank("browser automation", documents, limit=10)
index = Index(documents)  # amortize preprocessing
hits = index.rank("browser automation", algorithm="bm25")
report = evaluate(documents, judgments)
```

Hits contain string `id`, positive `score`, original `document`; ties use string ID, independent of input order. Repeated query terms are deduplicated. Empty/punctuation-only queries, no shared terms, empty catalogs and zero limits produce no hits. Negative/noninteger limits, duplicate IDs, invalid evidence and unknown algorithms are errors. CLI emits JSON; errors exit 2. No hidden corpus fallback.

Malformed catalog/judgment structures and invalid hash digests produce CLI errors (exit 2), not tracebacks. `evaluate --output` must be distinct from the catalog, judgments, hash manifest and every manifest-listed input. Normalized paths and hard-link aliases are protected; a distinct report file may be replaced. This is a local accidental-overwrite guard, not an atomic defense against concurrent hostile filesystem changes.

JSON decoder nesting exhaustion is also an input error (exit 2, no traceback). Only decoder `RecursionError` is converted; unrelated internal failures are not suppressed and recursion limits are not raised. Supported nesting capacity depends on the interpreter; no fixed depth or memory/time quota is promised. Six synthetic subprocess regressions exercise complete and truncated 20,000-level arrays in catalogs, judgments and manifests, preserving all input bytes and an existing output report. These are crash-safety checks, not relevance or demand evidence.

Tokenizer: Unicode NFKC + casefold, alphanumeric runs; underscores/punctuation separate terms. No stop list, stemming, phrase matching, synonym expansion or Chinese segmentation; `C++` becomes `c`.

## Comparison and measurement

Three fixed lexical algorithms share the same text:

- `overlap`: fraction of unique query terms matched.
- `tfidf`: cosine similarity with log TF and smoothed IDF.
- `bm25`: positive IDF, k1=1.2, b=0.75.

nDCG@10 uses exponential gain `2^grade - 1`. MRR uses the entire positive-score ranking and the first grade > 0 hit, not just ten hits. Unjudged documents count as zero **only as an incomplete-pool convention**, not a claim of irrelevance. Reports include judged@10 and per-query top ten with nullable grades. Choose the winner only on development nDCG, then MRR, then algorithm name; report both splits and every query on which another algorithm beats that winner in nDCG.

Reports additionally include `judgment_pool`: each query's deduplicated union of all three algorithm top-10 lists, with candidate, judged and unjudged counts, judged fraction and sorted unjudged IDs. Grade 0 counts as judged; no candidates gives coverage 0. Totals count query/document pairs, not globally unique documents. This identifies missing review work, not recall, relevance truth or uncertainty bounds. Existing per-algorithm judged@10 and metrics are unchanged. Dense-oracle tests cross-check the union; synthetic edge cases cover repeated candidates, grade-0 labels, reversed inputs and empty pools. Private review packets and mapping keys are not included in this release; no independent human review is claimed.

Latency: seven warm top-10 calls per query/algorithm after one warm-up, per-query median and nearest-rank p95; excludes I/O, indexing and full-ranking MRR. Split latency is the mean of query medians. Index build is timed separately. Seven samples are not an SLA; no timing assertions in selfcheck.

### Frozen real-corpus scope

The private build input contains **4,081 repository metadata entries**. It is not redistributed. The provisional source-reviewed judgment file has four development and four held-out intents, with 31 relevance assignments. Labels were individually read against description quotations by an assistant, **not independently reviewed by humans**, and must not be treated as human gold. No stars or automatically generated classifier labels are used as relevance truth.

Measured on Python 3.14.0 / Windows over the private frozen corpus. SHA-256 verification passed: `fb55848745d1eb5cdc0d53fb63e51af4c990134bc36bf0815fbab095e74affe4`. Index construction: **522.409 ms**. Four queries per split; all values below are macro averages. These are measurements against provisional labels, not relevance truth or demand evidence.

| Split | Algorithm | nDCG@10 | MRR | Warm latency ms | Judged@10 |
|---|---|---:|---:|---:|---:|
| Development | overlap | 0.489521 | 0.612500 | 0.633800 | 17.5% |
| Development | tfidf | 0.479669 | 0.593750 | 1.115950 | 12.5% |
| Development | bm25 | 0.419978 | 0.520833 | 0.954550 | 10.0% |
| Held-out | overlap | 0.642255 | 0.666667 | 0.502550 | 15.0% |
| Held-out | tfidf | 0.737827 | 0.875000 | 0.829250 | 20.0% |
| Held-out | bm25 | 0.774056 | 0.875000 | 0.699525 | 20.0% |

The development-selected winner is **overlap**, unchanged after observing held-out scores. Its seven algorithm/query nDCG losses are all represented below:

| Query intent | Better algorithm | overlap nDCG@10 | Better nDCG@10 |
|---|---|---:|---:|
| Browser automation CLI (development) | tfidf | 0.390698 | 0.556298 |
| Persistent SQLite memory (development) | bm25 | 0.312770 | 0.363114 |
| Code review security bugs (held-out) | tfidf / bm25 | 0.458199 | 0.726229 |
| Isolated WebAssembly runtime (held-out) | bm25 | 0.907284 | 0.979019 |
| Android/iOS automation (held-out) | tfidf / bm25 | 0.258688 | 0.458199 |

Conversely, on streaming speech/diarization, overlap scores 0.944848 versus 0.932778 for both others. In browser/mobile intents, full token coverage produces overlap ties; the string-ID tie rule places judged relevant items at rank 5/6, while tfidf places them at rank 1/2. This does not establish that unjudged items are irrelevant. Per-query nearest-rank p95 spans **0.0774–2.4874 ms**. Tiny warm measurements exclude input verification, I/O and index construction, and do not establish end-to-end performance. Private evaluation artifacts retain exact per-query results and all loss rankings; the real catalog and its labels are deliberately not bundled. Reproduce the mechanics with your own catalog and judgments, not these synthetic fixtures as a substitute for the private benchmark.

The source-reviewed splits have no identical query text, share two query tokens (`automation`, `code`; token-set Jaccard 2/26), and share five judged documents. These counts were verified by execution. The same reviewer saw both splits: this is a mechanical holdout, not a blind evaluation. Queries and labels were frozen before ranking; no parameters were tuned on these results.

## Limitations and next experiment

An incomplete, convenience-sampled pool and description-derived queries favor lexical matching. Metadata claims are not verified capabilities; lexical scores do not assess security, quality or popularity. Four held-out queries do not establish generalization. Nonsegmented Chinese and symbol-heavy identifiers lose distinctions. Ranking evaluation does not establish user demand.

Next obtain independent human adjudication, blind-review the union of algorithm top-10 results, freeze broader paraphrased queries, and test topic/document-disjoint splits. The 10–20% top-10 judgment coverage is too sparse for confident winner claims. Never use held-out results to tune parameters.

`selfcheck.py` exercises Unicode, empty/OOV input, limits, order-independent ties, ignored metadata, repeated words, duplicate IDs, exact BM25/TF-IDF arithmetic, known nDCG/MRR values including a relevant result at rank 11, invalid evidence, hashes/tampering/path escape, and CLI execution from isolated temporary directories. Supplied-catalog CLI edge cases cover duplicate descriptions, reversed input, no term matches, and zero nDCG/MRR when a judged-relevant document cannot be retrieved. Synthetic tests validate behavior only, not human relevance or demand.

The fifth iteration adds a test-only dense oracle in `selfcheck.py`: character-by-character tokenization, full document scans, independently expressed scoring and discounted-gain loops, and a full sort. It does not call the production tokenizer, text builder, index, rank or metrics. Six seeded 16-document catalogs, eight queries, three algorithms and both input orders give 288 complete-ranking comparisons and 1,152 top-k checks (limits 0/1/10/50). Synthetic evaluation checks metrics, aggregates, development selection and loss sets. Private checks also compare all 24 algorithm/query rankings and metrics over the frozen 4,081 entries; this corpus is not needed or bundled here. Score tolerance is relative 1e-12 / absolute 1e-14 for floating near-ties; separate tests retain exact string-ID tie checks. The release now has eleven checks; the private workspace has fourteen including three corpus checks. This verifies arithmetic and consumer-visible mechanics, not relevance truth, independent human judgment or demand. Earlier timing measurements above are retained, not a new performance claim.

Final fifth-iteration verification: all 14 workspace checks passed in 13.122 seconds, including input hashes and the real-corpus oracle; all 11 checks in a six-file isolated release copy passed in 9.647 seconds. Compilation and isolated search/evaluate CLIs passed. The verification wrapper hit outer/subprocess deadlines during redundant orchestration; separate release execution passed without production changes. Complete private logs retain those execution limits; none are presented as benchmark failures.

For stricter import isolation, `python -I -B selfcheck.py` loads its adjacent implementation by file location rather than relying on the current directory or module search path. The release directory contains only the six listed source, documentation, license and synthetic fixture files; real-corpus inputs and evaluation outputs are not included.

Seventh-iteration crash regressions use actual subprocesses with malformed user catalogs, judgments and manifests. Overwrite regressions preserve every input byte while attempting output to the catalog, judgments, manifest, a verified sidecar, a hard-link alias and a normalized parent-directory path; a separate existing report still evaluates successfully. Fixtures are synthetic and establish input safety only, not relevance or demand. Frozen-corpus arithmetic and relevance limitations above are unchanged.

Seventh-iteration verification: 16/16 workspace checks passed in 17.293 seconds, including frozen-input hashes and the real-corpus oracle. All 13 release checks passed in a six-file isolated copy in 15.509 seconds; isolated search and evaluation commands passed. These are regression checks, not new ranking-quality or latency measurements.

Eighth-iteration verification: workspace checks 16/16 passed (21.186 seconds); a six-file isolated release passed 13/13 checks (19.077 seconds), search and evaluation CLIs. Frozen-input SHA-256 and source compilation passed. Concurrent regression timings are not ranking benchmarks. No real corpus, copied audit captures or challenge outputs are included in this release.

Ninth-iteration numeric regression: for query `alpha beta gamma`, documents with respective term counts (1,2,3) and (3,2,1) have equal cosine scores when their document frequencies match. Sequential floating-point addition previously reversed the ID tie by about 1e-16. TF-IDF now uses `math.fsum` for document norms, query norms and candidate contributions; it does not round scores or merge near scores using a tolerance. Tests cover all six count permutations, reversed documents and description tokens, reordered/repeated query terms, top-1, distinct cosines, evaluation metrics and isolated CLI replay. This corrects accumulation-order artifacts, not all possible algebraic floating-point equivalences or cross-platform bitwise reproducibility. Overlap/BM25 formulas, provisional relevance labels and parameters are unchanged. The real-corpus table above remains explicitly the historical fourth-iteration measurement; synthetic regressions are not relevance or demand validation. Null `full_name` and string `topics` feedback is already rejected with exit 2; null now has an explicit regression as well.

Ninth-iteration verification: 17/17 private workspace checks passed in 24.182 seconds; a six-file isolated release passed 14/14 in 22.113 seconds. Root and isolated search/evaluate CLIs, four entry-point source compilations, frozen-input SHA-256 and release sensitive-pattern checks passed. The exact two-document regression now returns a,b with equal scores 0.9619609627739898. All 24 real algorithm/query top-10 ID lists and nDCG/MRR values match the fourth-iteration report; overlap remains the development winner. Current macro-mean warm medians (development/held-out, ms): overlap 0.716550/0.456225, tfidf 1.295175/1.050300, bm25 1.066100/0.688775. These single seven-sample runs do not establish a significant latency change. Accurate summation temporarily stores one squared contribution per document/unique-term pair during indexing, and one contribution per matching posting for TF-IDF queries; overlap/BM25 queries do not allocate those lists. Independent human relevance adjudication remains unresolved.

Tenth-iteration verification: 17/17 workspace checks passed in 20.965 seconds; a six-file isolated public copy passed 14/14 checks in 21.800 seconds, search and evaluation CLIs. Frozen-input hashes, in-memory compilation and release-content checks passed. Ranking implementation, labels and parameters are unchanged. Timings are regression-check durations, not ranking benchmarks. Separate private synthetic evidence-auditor challenges and copied inputs are deliberately excluded from this release; they do not validate retrieval relevance or demand.

Eleventh-iteration verification: workspace checks 18/18 passed (22.534 seconds); an isolated six-file release passed 15/15 (20.724 seconds). Real and isolated search/evaluate CLIs, source compilation, frozen-input hashes and release-content checks passed. On the private frozen corpus, the three-algorithm top-10 union has 125 query/document pairs, of which only 15 are judged (12%) and 110 await review. All 24 algorithm/query top-10 lists and nDCG/MRR values match the historical fourth-iteration report; overlap remains the development-selected winner. These counts quantify incomplete review coverage, not relevance quality or demand. Private ungraded review cards are prepared but no independent human adjudication has occurred. Regression durations are not retrieval latency measurements.
