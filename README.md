# Retrieval Arena

Status: standalone offline retrieval with synthetic defaults, independent arithmetic checks and explicit provisional-label limitations. The twenty-ninth private iteration measures duplicate-removal collection-statistic sensitivity without changing production retrieval, labels, parameters or the development-selected winner. Python 3.10+, standard library only. MIT licensed. Relevance assignments remain provisional assistant judgments, **not independent human gold**.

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

JSON files must not contain bare `NaN`, `Infinity` or `-Infinity`, or duplicate members within one object. Duplicate detection compares decoded keys exactly, including escape-equivalent keys, and rejects even identical repeated values. Errors exit 2 without a traceback and leave inputs and existing reports unchanged. Quoted strings such as `"NaN"`, case-distinct keys and repeated keys in separate objects remain valid. This policy prevents last-member-wins parsing from silently changing descriptions, grades or hash manifests; it does not establish relevance, enforce resource quotas, or redefine numeric exponent overflow as invalid JSON syntax. Synthetic regressions cover all three input roles through search, evaluation stdout/report and sensitivity report paths, including no-hit queries that previously hid invalid constants. Historical real-corpus measurements retain their original scope.

CLI output uses ASCII-escaped JSON (also valid UTF-8), preserving decoded string values and object keys, including JSON-escaped lone surrogates. Non-ASCII text is escaped rather than replaced or discarded. Previously a surrogate in judgment status could fail UTF-8 encoding after opening an existing output report, leaving it empty. Isolated subprocess regressions cover lone high/low surrogates, Chinese and valid non-BMP characters, nested metadata keys, descriptions, query IDs and status through search, evaluate stdout and evaluate --output; input bytes and unrelated reports remain unchanged. This is serialization safety, not an atomic-write guarantee against disk failures or concurrent writers. Synthetic Unicode checks provide no relevance or demand evidence.

Tokenizer: Unicode NFKC + casefold, alphanumeric runs; underscores/punctuation separate terms. No stop list, stemming, phrase matching, synonym expansion or Chinese segmentation; `C++` becomes `c`.

## Comparison and measurement

Three fixed lexical algorithms share the same text:

- `overlap`: fraction of unique query terms matched.
- `tfidf`: cosine similarity with log TF and smoothed IDF.
- `bm25`: positive IDF, k1=1.2, b=0.75.

nDCG@10 uses exponential gain `2^grade - 1`. MRR uses the entire positive-score ranking and the first grade > 0 hit, not just ten hits. Unjudged documents count as zero **only as an incomplete-pool convention**, not a claim of irrelevance. Reports include judged@10 and per-query top ten with nullable grades. Choose the winner only on development nDCG, then MRR, then algorithm name; report both splits and every query on which another algorithm beats that winner in nDCG.

Reports additionally include `judgment_pool`: each query's deduplicated union of all three algorithm top-10 lists, with candidate, judged and unjudged counts, judged fraction and sorted unjudged IDs. Grade 0 counts as judged; no candidates gives coverage 0. Totals count query/document pairs, not globally unique documents. This identifies missing review work, not recall, relevance truth or uncertainty bounds. Existing per-algorithm judged@10 and metrics are unchanged. Dense-oracle tests cross-check the union; synthetic edge cases cover repeated candidates, grade-0 labels, reversed inputs and empty pools. Private review packets and mapping keys are not included in this release; no independent human review is claimed.

Latency: seven warm top-10 calls per query/algorithm after one warm-up, per-query median and nearest-rank p95; excludes I/O, indexing and full-ranking MRR. Split latency is the mean of query medians. Index build is timed separately. Seven samples are not an SLA; no timing assertions in selfcheck.

### Judgment deletion sensitivity

```console
python sensitivity.py --catalog example_catalog.json --judgments example_judgments.json --output sensitivity.json
python sensitivity.py --catalog catalog.json --judgments judgments.json --hashes input_hashes.json --output sensitivity.json
```

The standalone `sensitivity.py` freezes complete positive-score rankings, omits each existing query/document judgment once and independently recomputes nDCG@10, full-ranking MRR and split macro means. Deletion means unjudged under the existing incomplete-pool zero convention, not a new irrelevant label. Selection uses development only; held-out deletions must not change the development winner. Reports retain each trial, winner counts and metric ranges by the deleted judgment's split. Trials left without any positive labels are explicitly counted and use zero metrics; the production evaluator still requires a positive judgment per query. Inputs and manifest sidecars are protected from output overwrite using the same guard as evaluation. No labels, scoring parameters or tie policy are changed.

This is local sensitivity to existing provisional labels, not independent adjudication, confidence intervals, bounds over unknown relevance, or demand validation. Tests compare every synthetic omission against a dense metric oracle, including grade-0 and sole-positive deletion, empty hits, unretrieved ideal labels, rank-11 MRR and reversed documents. A real isolated CLI checks report replacement and input preservation. Synthetic results establish mechanics only.

Nineteenth-iteration real-corpus result: 31 omissions from the existing 31 provisional judgments over 4,081 frozen entries (16 development, 15 held-out). Development omissions select overlap 13 times, TF-IDF 3 times and BM25 0 times; all 15 held-out omissions retain the baseline overlap development winner. The three changes remove one browser grade-2 label, one SQLite-memory grade-2 label, or one observability grade-1 label. Development overlap nDCG@10 spans 0.307964–0.514523, MRR 0.375000–0.612500; held-out overlap nDCG@10 spans 0.513712–0.665434. No real trial loses all positive labels; that boundary is covered synthetically. An independent dense oracle verifies 372 trial aggregate metrics and all 31 selections. These deterministic local perturbations do not estimate missing relevance or confidence, and do not change the default winner. Historical latency measurements below are unchanged.

Complete default verification passed 23/23 workspace checks (13.421 seconds internally) and 20/20 checks in a standalone seven-file release (8.763 seconds internally), including the existing numeric-tie, Unicode, malformed-document and decoder regressions. Isolated search, evaluation and deletion-sensitivity CLIs passed, as did source compilation, frozen-input hashes and release hygiene checks. Regression durations are not retrieval latency benchmarks. No private corpus, judgments or per-document trial outputs are redistributed.

### Whole-query deletion sensitivity

The same `sensitivity.py` command now also reports `query_omissions`: omit one whole query per trial, reuse fixed full rankings and per-query metrics, and recompute split macro means. Trials report remaining query counts, aggregates and development-only winner changes; summaries count winners by removed split. An empty split has null aggregates, not fabricated zero performance. Omitting the only development query gives a null winner and null change flag, counted as unselectable; held-out data is never a selection fallback. Omitting the only held-out query still permits selection from development. Existing per-label deletion results are unchanged.

Synthetic dense-oracle checks cover opposing query preferences and a winner switch, no-hit queries, singleton splits, reversed documents, input preservation and the isolated CLI response. Private verification cross-checks all eight real query omissions over the frozen catalog; no private query/document outputs are distributed. This is deterministic local influence analysis, not a confidence interval, independent relevance review or demand evidence. It does not change the default winner or tune against held-out results.

Twenty-first-iteration real measurement: omitting each of four development queries selects overlap twice, TF-IDF twice and BM25 zero times. Removing the SQLite-memory query or the observability query switches the winner to TF-IDF; all four held-out query omissions retain overlap. An independent dense oracle checks 96 aggregate metrics and eight selections. All 31 earlier per-label omission trials remain identical. Complete default checks pass 24/24 in the private workspace (21.864 seconds internally) and 21/21 in the isolated seven-file release (10.288 seconds internally); search, evaluation, sensitivity CLI, compilation, MIT/release hygiene and frozen-input hashes pass. Real top-10 rankings and nDCG/MRR retain their fourth-iteration values. These check durations are not retrieval latency or future timeout guarantees; provisional judgments are not human gold.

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

### Query-level resampling scope

The private measurement enumerates all 256 equally weighted ordered draws of the four existing development queries, compressed into 35 count vectors with multinomial weights. Each draw selects by development nDCG, MRR and algorithm name only; held-out queries never enter sampling or selection. An independent ordered-draw enumeration checks winner counts. All 48 original query/algorithm metrics are cross-checked against the dense arithmetic oracle.

For each split, three algorithm pairs and two metrics give 12 exploratory paired comparisons. Each enumerates all 16 sign assignments of four query differences and reports the fraction whose absolute sum is at least the observed one. Equality is included; zero differences retain all assignments. Exact rational arithmetic on frozen binary-float metrics avoids summation boundary drift. Synthetic boundaries cover all-positive, cancelling, zero and singleton differences, ties, opposing preferences and reversed queries. The smallest attainable two-sided fraction with four queries is 2/16.

These perturbations describe the eight convenience queries and existing provisional labels, not a population winner probability, confidence interval, independent relevance judgment or demand. Sign exchangeability is unestablished and the exploratory fractions are not corrected for multiple comparisons. No parameters, labels or default winner change. Private per-query reports and real inputs are deliberately not redistributed; the synthetic examples cannot reproduce real-corpus conclusions or substitute for human review.

Twenty-fifth-iteration observation: among the 256 development draws, overlap wins **129**, TF-IDF **95** and BM25 **32**; the unchanged original four-query selection remains overlap. The 12 two-sided sign-flip fractions span **0.25–1.0**, with the minimum on held-out overlap versus BM25 nDCG (mean difference **-0.131802**). These are descriptive results, not statistical superiority or population probabilities. Complete default checks pass 25/25 privately (35.797 seconds internally) and 22/22 in the isolated release (14.090 seconds); the measurement script takes 1.911 seconds. Private/isolated CLIs, compilation, frozen hashes and input preservation pass. All 24 real top-10 lists and quality metrics match the historical baseline. Durations are regression timings, not retrieval latency or future timeout guarantees.

### Duplicate-representation audit scope

The twenty-seventh private iteration groups all 4,081 frozen entries by exact index text and separately by complete normalized token-frequency vectors, excluding owner and popularity. An independent field assembly and character tokenizer cross-check every vector; a pairwise synthetic oracle covers owner changes, case/token-order normalization, unequal term frequencies, empty representations, grade zero, distinct-ID cross-split duplicates, existing shared IDs, no-hit pools, singleton catalogs and reversed documents. Reversing the real catalog leaves the complete audit unchanged.

Exact nonempty index text gives **4 groups, 18 entries, 14 excess entries**; token-frequency equality gives **3 groups, 18 entries, 15 excess entries**. The largest group is nine under either definition; there are no empty representations. Neither definition finds a duplicate group touching judged documents, distinct-ID equivalent judged pairs across splits, or redundant equivalents within the three-algorithm top-10 union. The existing **five shared judged IDs** across splits remain: zero additional distinct-ID duplicates does not establish independence. No semantic near-duplicate detection or repository-identity verification is claimed. Grades are not transferred between equal representations; no deduplication or winner changes occur. Duplicates still affect corpus document frequencies and mean length; their removal is not measured here. Private ID-level groups and source text are not redistributed. Synthetic checks establish mechanics, not relevance truth or demand.

### Duplicate-removal counterfactual scope

The twenty-ninth private iteration separately removes excess nonempty exact-text and token-frequency equivalents in memory. All judged IDs survive, including grade zero and conflicting equivalent labels; no grades transfer. Groups without judgments retain their smallest string ID; empty representations all survive. Original rankings, filter-only rankings with old scores, and rebuilt-index rankings separate candidate deletion from collection-statistic effects. Independent character tokenization verifies every representation; dense formulas check 144 complete query/algorithm rankings and metrics across the original and two reduced catalogs, including reversed input. Synthetic boundaries exercise protected equivalents, grade zero, empty representations, unequal frequencies, no hits, empty/singleton catalogs and input preservation.

Exact text removes **14** entries (4,067 remain); token counts remove **15** (4,066 remain). Both change **75** term document frequencies. Mean token length changes from **37.178633** to **37.137694** or **37.134776** respectively. Neither directly removes a top-10 result across 24 algorithm/query lists. Each rebuilt index changes **two** top-10 orderings, both on the held-out speech query (TF-IDF and BM25). All 24 nDCG/MRR values, split means and the development overlap winner remain unchanged under each counterfactual. Unjudged ordering can change without sparse labels registering a quality change: unchanged metrics do not imply duplicates have no effect. This is fixed-query sensitivity, not a production deduplication change, relevance truth, semantic duplicate detection or demand validation. Private per-ID reports and real data are not redistributed. Historical latency measurements retain their original scope; no new human review is claimed.

## Limitations and next experiment

An incomplete, convenience-sampled pool and description-derived queries favor lexical matching. Metadata claims are not verified capabilities; lexical scores do not assess security, quality or popularity. Four held-out queries do not establish generalization. Nonsegmented Chinese and symbol-heavy identifiers lose distinctions. Ranking evaluation does not establish user demand.

Next obtain independent human adjudication, blind-review the union of algorithm top-10 results, freeze broader paraphrased queries, and test topic/document-disjoint splits. The 10–20% top-10 judgment coverage is too sparse for confident winner claims. Never use held-out results to tune parameters.

`selfcheck.py` exercises Unicode, empty/OOV input, limits, order-independent ties, ignored metadata, repeated words, duplicate IDs, exact BM25/TF-IDF arithmetic, known nDCG/MRR values including a relevant result at rank 11, invalid evidence, hashes/tampering/path escape, and CLI execution from isolated temporary directories. Supplied-catalog CLI edge cases cover duplicate descriptions, reversed input, no term matches, and zero nDCG/MRR when a judged-relevant document cannot be retrieved. Synthetic tests validate behavior only, not human relevance or demand.

The fifth iteration adds a test-only dense oracle in `selfcheck.py`: character-by-character tokenization, full document scans, independently expressed scoring and discounted-gain loops, and a full sort. It does not call the production tokenizer, text builder, index, rank or metrics. Six seeded 16-document catalogs, eight queries, three algorithms and both input orders give 288 complete-ranking comparisons and 1,152 top-k checks (limits 0/1/10/50). Synthetic evaluation checks metrics, aggregates, development selection and loss sets. Private checks also compare all 24 algorithm/query rankings and metrics over the frozen 4,081 entries; this corpus is not needed or bundled here. Score tolerance is relative 1e-12 / absolute 1e-14 for floating near-ties; separate tests retain exact string-ID tie checks. The release now has eleven checks; the private workspace has fourteen including three corpus checks. This verifies arithmetic and consumer-visible mechanics, not relevance truth, independent human judgment or demand. Earlier timing measurements above are retained, not a new performance claim.

Final fifth-iteration verification: all 14 workspace checks passed in 13.122 seconds, including input hashes and the real-corpus oracle; all 11 checks in a six-file isolated release copy passed in 9.647 seconds. Compilation and isolated search/evaluate CLIs passed. The verification wrapper hit outer/subprocess deadlines during redundant orchestration; separate release execution passed without production changes. Complete private logs retain those execution limits; none are presented as benchmark failures.

For stricter import isolation, `python -I -B selfcheck.py` loads adjacent implementations by file location rather than relying on the current directory or module search path. The release contains seven files: `project.py`, `sensitivity.py`, `selfcheck.py`, `README.md`, `LICENSE`, `example_catalog.json` and `example_judgments.json`. Real-corpus inputs, review packets and private evaluation outputs are not included.

Seventh-iteration crash regressions use actual subprocesses with malformed user catalogs, judgments and manifests. Overwrite regressions preserve every input byte while attempting output to the catalog, judgments, manifest, a verified sidecar, a hard-link alias and a normalized parent-directory path; a separate existing report still evaluates successfully. Fixtures are synthetic and establish input safety only, not relevance or demand. Frozen-corpus arithmetic and relevance limitations above are unchanged.

Seventh-iteration verification: 16/16 workspace checks passed in 17.293 seconds, including frozen-input hashes and the real-corpus oracle. All 13 release checks passed in a six-file isolated copy in 15.509 seconds; isolated search and evaluation commands passed. These are regression checks, not new ranking-quality or latency measurements.

Eighth-iteration verification: workspace checks 16/16 passed (21.186 seconds); a six-file isolated release passed 13/13 checks (19.077 seconds), search and evaluation CLIs. Frozen-input SHA-256 and source compilation passed. Concurrent regression timings are not ranking benchmarks. No real corpus, copied audit captures or challenge outputs are included in this release.

Ninth-iteration numeric regression: for query `alpha beta gamma`, documents with respective term counts (1,2,3) and (3,2,1) have equal cosine scores when their document frequencies match. Sequential floating-point addition previously reversed the ID tie by about 1e-16. TF-IDF now uses `math.fsum` for document norms, query norms and candidate contributions; it does not round scores or merge near scores using a tolerance. Tests cover all six count permutations, reversed documents and description tokens, reordered/repeated query terms, top-1, distinct cosines, evaluation metrics and isolated CLI replay. This corrects accumulation-order artifacts, not all possible algebraic floating-point equivalences or cross-platform bitwise reproducibility. Overlap/BM25 formulas, provisional relevance labels and parameters are unchanged. The real-corpus table above remains explicitly the historical fourth-iteration measurement; synthetic regressions are not relevance or demand validation. Null `full_name` and string `topics` feedback is already rejected with exit 2; null now has an explicit regression as well.

Ninth-iteration verification: 17/17 private workspace checks passed in 24.182 seconds; a six-file isolated release passed 14/14 in 22.113 seconds. Root and isolated search/evaluate CLIs, four entry-point source compilations, frozen-input SHA-256 and release sensitive-pattern checks passed. The exact two-document regression now returns a,b with equal scores 0.9619609627739898. All 24 real algorithm/query top-10 ID lists and nDCG/MRR values match the fourth-iteration report; overlap remains the development winner. Current macro-mean warm medians (development/held-out, ms): overlap 0.716550/0.456225, tfidf 1.295175/1.050300, bm25 1.066100/0.688775. These single seven-sample runs do not establish a significant latency change. Accurate summation temporarily stores one squared contribution per document/unique-term pair during indexing, and one contribution per matching posting for TF-IDF queries; overlap/BM25 queries do not allocate those lists. Independent human relevance adjudication remains unresolved.

Tenth-iteration verification: 17/17 workspace checks passed in 20.965 seconds; a six-file isolated public copy passed 14/14 checks in 21.800 seconds, search and evaluation CLIs. Frozen-input hashes, in-memory compilation and release-content checks passed. Ranking implementation, labels and parameters are unchanged. Timings are regression-check durations, not ranking benchmarks. Separate private synthetic evidence-auditor challenges and copied inputs are deliberately excluded from this release; they do not validate retrieval relevance or demand.

Eleventh-iteration verification: workspace checks 18/18 passed (22.534 seconds); an isolated six-file release passed 15/15 (20.724 seconds). Real and isolated search/evaluate CLIs, source compilation, frozen-input hashes and release-content checks passed. On the private frozen corpus, the three-algorithm top-10 union has 125 query/document pairs, of which only 15 are judged (12%) and 110 await review. All 24 algorithm/query top-10 lists and nDCG/MRR values match the historical fourth-iteration report; overlap remains the development-selected winner. These counts quantify incomplete review coverage, not relevance quality or demand. Private ungraded review cards are prepared but no independent human adjudication has occurred. Regression durations are not retrieval latency measurements.

Sixteenth-iteration numeric regression: BM25 query `alpha beta gamma` over documents with term frequencies (1,3,4) and (4,3,1), equal lengths and equal document frequencies previously inverted the ID tie by about 1e-16. BM25 now uses `math.fsum` over matching contributions, like TF-IDF; overlap is unchanged. This stores one contribution per matching posting during BM25 retrieval. Regression checks cover six frequency permutations, reversed documents/description tokens/query terms, repeated query terms, top-1, distinct scores, public API, evaluation metrics and isolated search/evaluate CLIs. No claim of recognizing every algebraically equivalent score or cross-platform bitwise reproducibility. Historical real-corpus measurements above retain their original scope; synthetic checks are not relevance or demand validation. Private audit challenges and copied captures are not included in this release.

Seventeenth-iteration measurement: 128 seeded exact-score tie permutations on the private 4,081-entry frozen catalog, using the existing eight queries and 31 provisional judgments. Each query/trial shares random document priorities across algorithms; only exactly equal floating scores may reorder, never near scores. Selection uses development nDCG/MRR/name only; held-out scores are reported, not used for selection. Development winner counts: overlap 34, TF-IDF 94, BM25 0. Default string-ID ties remain unchanged and still select overlap. Across these permutations overlap development nDCG@10 ranges 0.299030–0.670154 (median 0.428097), MRR 0.332602–0.875000; held-out nDCG ranges 0.600867–0.823130 (median 0.681755), MRR 0.666667–1.000000. TF-IDF/BM25 metrics are unchanged in these samples. All 24 default full rankings match reversed-input rankings exactly, and default top-10/quality metrics match the historical report. This is sensitivity under sparse provisional labels, not a confidence interval, improved policy, independent relevance truth or demand evidence. The seed is 17132026; 128 trials are not exhaustive. No private inputs or review packets are bundled. Historical latency measurements above are unchanged.

Eighteenth-iteration selfcheck change: repeated numeric-tie, Unicode, malformed-input, overwrite-protection and supplied-catalog cases run the temporary standalone script's actual `__main__` through `runpy`, capturing stdout/stderr and restoring argv, working directory and bytecode settings. All existing result, error-code and file-preservation assertions remain. These in-process replays do not enforce a timeout or provide process isolation. Six deep-JSON cases and six isolated-release CLI smoke calls still launch actual Python subprocesses. Final verification uses the complete default selfcheck, not a selected test subset. This changes check orchestration only, not retrieval behavior; synthetic regressions establish neither relevance nor demand. Private copied-target challenges, captures and reports are excluded from this bundle.

Eighteenth-iteration verification: the complete default workspace check passed 21/21 (11.873 seconds internally; 12.761 seconds total process time); the isolated six-file release passed 18/18 (7.550 internally; 8.317 total). No selected test subset. Isolated search and evaluation, private search, in-memory source compilation, frozen-input SHA-256 and release-content/MIT checks passed. Private data and labels were unchanged. These are single-run regression durations, not retrieval latency benchmarks or a future timeout guarantee. Historical real-corpus measurements and their provisional-label limitations above remain unchanged.

Twentieth-iteration scope: private synthetic auditor challenges exercise structural contracts only, not retrieval relevance, real-corpus audit accuracy or demand. The retrieval release remains these seven standalone files with synthetic defaults; full default selfchecks and isolated search/evaluation/sensitivity commands are retained. Historical corpus measurements above keep their original scope; no new relevance labels or winner selection are inferred from challenge results.

Twenty-eighth-iteration scope: a separate copied-auditor challenge exercises 70 independently generated synthetic cases (20 controls, 50 corruptions), reporting zero false positives, 25 accepted corruptions and zero crashes. Observed failures concern strict URI path characters and nonstandard JSON constants. These are structural-contract observations about that copy, not retrieval relevance, real audit accuracy, factual certification or demand evidence. Copied targets, real captures and challenge inputs are not part of this release. Frozen real-corpus measurements above retain their original scope; independent human relevance review remains outstanding.
