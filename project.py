"""Offline lexical retrieval. Standard library only; input text is never executed."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cached_property
import hashlib
import heapq
import json
import math
from pathlib import Path
import platform
import re
import statistics
import time
import tempfile
import unicodedata

ALGORITHMS = ("overlap", "tfidf", "bm25")


def identifier(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("id must be a nonempty string or integer")
    return str(value)


def validate_document(document):
    if not isinstance(document, dict):
        raise ValueError("catalog entries must be objects")
    identity = identifier(document["id"])
    if not isinstance(document.get("full_name", ""), str):
        raise ValueError("full_name must be a string")
    for field in ("description", "language"):
        if document.get(field) is not None and not isinstance(document[field], str):
            raise ValueError(field + " must be a string or null")
    topics = document.get("topics")
    if topics is not None and (not isinstance(topics, list)
                               or any(not isinstance(topic, str) for topic in topics)):
        raise ValueError("topics must be an array of strings or null")
    return identity


def tokenize(text):
    """NFKC + casefold; Unicode alphanumeric runs, excluding underscores."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def document_text(document):
    # Deliberately exclude popularity, labels, discovery queries, URLs and owner.
    name = document.get("full_name", "").rsplit("/", 1)[-1]
    return " ".join((name, document.get("description") or "",
                     " ".join(document.get("topics") or []),
                     document.get("language") or ""))


class Index:
    def __init__(self, documents):
        self.documents = {}
        self.lengths = {}
        self.postings = defaultdict(list)
        for document in documents:
            identity = validate_document(document)
            if identity in self.documents:
                raise ValueError("duplicate document id: " + identity)
            self.documents[identity] = document
            counts = Counter(tokenize(document_text(document)))
            self.lengths[identity] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((identity, count))
        self.size = len(self.documents)
        self.average_length = sum(self.lengths.values()) / self.size if self.size else 0.0

    @cached_property
    def idf(self):
        return {term: math.log((1 + self.size) / (1 + len(rows))) + 1
                for term, rows in self.postings.items()}

    @cached_property
    def norms(self):
        norm_squared = defaultdict(list)
        for term, rows in self.postings.items():
            for identity, count in rows:
                norm_squared[identity].append(((1 + math.log(count)) * self.idf[term]) ** 2)
        return {identity: math.sqrt(math.fsum(values))
                for identity, values in norm_squared.items()}

    def rank(self, query, limit=10, algorithm="bm25"):
        if algorithm not in ALGORITHMS:
            raise ValueError("unknown algorithm: " + algorithm)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        terms = set(tokenize(query))  # Repeating a query term does not boost it.
        if not terms or not limit or not self.size:
            return []
        scores = defaultdict(int) if algorithm == "overlap" else {}
        if algorithm != "overlap":
            contributions = defaultdict(list)
        if algorithm == "tfidf":
            query_norm = math.sqrt(math.fsum(self.idf[t] ** 2 for t in terms if t in self.idf))
        for term in sorted(terms):
            rows = self.postings.get(term, ())
            if algorithm == "bm25":
                idf = math.log1p((self.size - len(rows) + 0.5) / (len(rows) + 0.5))
            for identity, count in rows:
                if algorithm == "overlap":
                    scores[identity] += 1
                elif algorithm == "tfidf":
                    contributions[identity].append((1 + math.log(count)) * self.idf[term] ** 2
                                                   / (self.norms[identity] * query_norm))
                else:
                    # Fixed, conventional parameters; no held-out tuning.
                    normalization = 1.2 * (0.25 + 0.75 * self.lengths[identity] / self.average_length)
                    contributions[identity].append(idf * count * 2.2 / (count + normalization))
        if algorithm == "overlap":
            scores = {identity: count / len(terms) for identity, count in scores.items()}
        if algorithm != "overlap":
            # Preserve symmetric sums without rounding distinct scores into ties.
            scores = {identity: math.fsum(values) for identity, values in contributions.items()}
        best = heapq.nsmallest(limit, scores, key=lambda identity: (-scores[identity], identity))
        return [{"id": identity, "score": scores[identity], "document": self.documents[identity]}
                for identity in best]


def rank(query, documents, limit=10):
    """BM25 hits with positive scores, stable string-ID ties; accepts reusable Index."""
    index = documents if isinstance(documents, Index) else Index(documents)
    return index.rank(query, limit)


def metrics(identities, grades):
    """nDCG@10 with exponential gain, and full-list binary MRR (grade > 0)."""
    def dcg(values):
        return sum((2 ** grade - 1) / math.log2(position + 2)
                   for position, grade in enumerate(values))
    ideal = dcg(sorted(grades.values(), reverse=True)[:10])
    actual = dcg([grades.get(identity, 0) for identity in identities[:10]])
    reciprocal = next((1 / position for position, identity in enumerate(identities, 1)
                       if grades.get(identity, 0) > 0), 0.0)
    return {"ndcg_at_10": actual / ideal if ideal else 0.0, "mrr": reciprocal}


def validate_judgments(index, judgments):
    if not isinstance(judgments, dict):
        raise ValueError("judgments must be an object")
    queries = judgments["queries"]
    if not isinstance(queries, list) or not queries:
        raise ValueError("judgments must contain a nonempty queries array")
    query_ids = set()
    for query in queries:
        if not isinstance(query, dict):
            raise ValueError("queries must be objects")
        query_id = identifier(query["id"])
        if query_id in query_ids:
            raise ValueError("duplicate query id")
        query_ids.add(query_id)
        if query["split"] not in ("development", "held_out") or not tokenize(query["text"]):
            raise ValueError("invalid split or empty query")
        if not isinstance(query["labels"], list):
            raise ValueError("labels must be an array")
        seen = set()
        for label in query["labels"]:
            if not isinstance(label, dict):
                raise ValueError("labels must be objects")
            identity = identifier(label["id"])
            if identity in seen or identity not in index.documents:
                raise ValueError("duplicate or missing labeled document: " + identity)
            seen.add(identity)
            if type(label["grade"]) is not int or label["grade"] not in (0, 1, 2):
                raise ValueError("grades must be 0, 1, or 2")
            evidence = label["quote"]
            if not isinstance(evidence, str) or not evidence or evidence not in (index.documents[identity].get("description") or ""):
                raise ValueError("quote must be an exact nonempty description substring")
            if not isinstance(label["reason"], str) or not label["reason"].strip():
                raise ValueError("label requires a rationale")
        if not any(label["grade"] > 0 for label in query["labels"]):
            raise ValueError("each query needs at least one positive judgment")
    if {q["split"] for q in queries} != {"development", "held_out"}:
        raise ValueError("both development and held_out queries are required")


def percentile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def evaluate(documents, judgments):
    """Evaluate supplied judgments, not ground truth; report incomplete-pool scope."""
    start = time.perf_counter_ns()
    index = documents if isinstance(documents, Index) else Index(documents)
    # Evaluation compares all scorers; include lazy TF-IDF preparation in build time.
    index.norms
    build_ms = (time.perf_counter_ns() - start) / 1e6
    validate_judgments(index, judgments)
    queries = judgments["queries"]
    rows = []
    diagnostics = []
    for query in queries:
        grades = {str(label["id"]): label["grade"] for label in query["labels"]}
        positive_ids = {identity for identity, grade in grades.items() if grade > 0}
        terms = set(tokenize(query["text"]))
        for algorithm in ALGORITHMS:
            # Full ranking for uncensored MRR. Latency below measures warm top-10 only.
            hits = index.rank(query["text"], index.size, algorithm)
            identities = [hit["id"] for hit in hits]
            if algorithm == ALGORITHMS[0]:
                diagnostics.append({"query_id": query["id"], "split": query["split"],
                                    "terms": sorted(terms),
                                    "oov_terms": sorted(terms - index.postings.keys()),
                                    "candidate_documents": len(identities)})
            retrieved_positive = positive_ids.intersection(identities)
            top_positive = positive_ids.intersection(identities[:10])
            index.rank(query["text"], 10, algorithm)
            timings = []
            for _ in range(7):
                start = time.perf_counter_ns()
                index.rank(query["text"], 10, algorithm)
                timings.append((time.perf_counter_ns() - start) / 1e6)
            rows.append({"query_id": query["id"], "split": query["split"],
                         "algorithm": algorithm, **metrics(identities, grades),
                         "latency_ms_median": statistics.median(timings),
                         "latency_ms_p95": percentile95(timings),
                         "judged_at_10": sum(i in grades for i in identities[:10]) / min(10, len(identities))
                         if identities else 0.0,
                         "positive_judgments": {
                             "total": len(positive_ids), "retrieved": len(retrieved_positive),
                             "retrieved_at_10": len(top_positive),
                             "retrieved_fraction": len(retrieved_positive) / len(positive_ids),
                             "retrieved_at_10_fraction": len(top_positive) / len(positive_ids),
                             "unretrieved_ids": sorted(positive_ids - retrieved_positive),
                             "outside_top10_ids": sorted(retrieved_positive - top_positive)},
                         "top10": [{"id": i, "grade": grades.get(i),
                                    "score": hits[position]["score"]}
                                   for position, i in enumerate(identities[:10])]})
    aggregates = {}
    for split in ("development", "held_out"):
        aggregates[split] = {}
        for algorithm in ALGORITHMS:
            group = [row for row in rows if row["split"] == split and row["algorithm"] == algorithm]
            aggregates[split][algorithm] = {
                key: statistics.mean(row[key] for row in group)
                for key in ("ndcg_at_10", "mrr", "latency_ms_median", "judged_at_10")}
    winner = min(ALGORITHMS, key=lambda a: (-aggregates["development"][a]["ndcg_at_10"],
                                          -aggregates["development"][a]["mrr"], a))
    losses = []
    for row in rows:
        winning_row = next(r for r in rows if r["query_id"] == row["query_id"] and r["algorithm"] == winner)
        if row["ndcg_at_10"] > winning_row["ndcg_at_10"] + 1e-12:
            losses.append({"query_id": row["query_id"], "split": row["split"],
                           "better_algorithm": row["algorithm"], "winner_ndcg": winning_row["ndcg_at_10"],
                           "better_ndcg": row["ndcg_at_10"], "winner_top10": winning_row["top10"],
                           "better_top10": row["top10"]})
    pools = []
    for query in queries:
        candidates = {hit["id"] for row in rows if row["query_id"] == query["id"]
                      for hit in row["top10"]}
        judged = {str(label["id"]) for label in query["labels"]}
        missing = sorted(candidates - judged)
        count = len(candidates)
        pools.append({"query_id": query["id"], "split": query["split"],
                      "candidates": count, "judged": count - len(missing),
                      "unjudged": len(missing),
                      "judged_fraction": (count - len(missing)) / count if count else 0.0,
                      "unjudged_ids": missing})
    pool_size = sum(pool["candidates"] for pool in pools)
    pool_judged = sum(pool["judged"] for pool in pools)
    development = [q for q in queries if q["split"] == "development"]
    held = [q for q in queries if q["split"] == "held_out"]
    dev_tokens = {t for q in development for t in tokenize(q["text"])}
    held_tokens = {t for q in held for t in tokenize(q["text"])}
    dev_docs = {str(l["id"]) for q in development for l in q["labels"]}
    held_docs = {str(l["id"]) for q in held for l in q["labels"]}
    equivalent = {}
    for diagnostic in diagnostics:
        signature = tuple(diagnostic["terms"])
        group = equivalent.setdefault(signature, {"development": [], "held_out": []})
        group[diagnostic["split"]].append(diagnostic["query_id"])
    equivalent_groups = [
        {"terms": list(signature),
         "development_query_ids": sorted(group["development"], key=identifier),
         "held_out_query_ids": sorted(group["held_out"], key=identifier)}
        for signature, group in sorted(equivalent.items())
        if group["development"] and group["held_out"]]
    return {"schema_version": 1, "documents": index.size,
            "judgment_status": judgments.get("status", "unspecified; not certified human gold"),
            "scope": "Incomplete judged pool; unjudged treated as zero, not proven irrelevant. "
                     "MRR uses all positive-score hits; nDCG is at 10. No demand validation.",
            "environment": {"python": platform.python_version(), "platform": platform.system()},
            "index_build_ms": build_ms,
            "latency_scope": "7 warm top-10 calls per algorithm/query; excludes IO and index; "
                             "p95 is per-query nearest-rank over 7 samples, not an SLA",
            "aggregates": aggregates, "development_winner": winner, "winner_losses": losses,
            "query_diagnostics": diagnostics,
            "judgment_pool": {"depth_per_algorithm": 10, "query_document_pairs": pool_size,
                              "judged": pool_judged, "unjudged": pool_size - pool_judged,
                              "judged_fraction": pool_judged / pool_size if pool_size else 0.0,
                              "queries": pools},
            "overlap": {"exact_queries": sorted({q["text"] for q in development} & {q["text"] for q in held}),
                        "equivalent_query_groups": equivalent_groups,
                        "shared_tokens": sorted(dev_tokens & held_tokens),
                        "token_jaccard": len(dev_tokens & held_tokens) / len(dev_tokens | held_tokens),
                        "shared_judged_document_ids": sorted(dev_docs & held_docs)},
            "per_query": rows}


def reject_constant(value):
    raise ValueError("nonstandard JSON constant: " + value)


def unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def load_json(path):
    """Reject ambiguous members, non-JSON constants and decoder exhaustion."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_members)
    except RecursionError as error:
        raise ValueError("JSON nesting exceeds decoder capacity") from error


def verify_inputs(catalog, manifest):
    """Verify every manifest entry; paths must remain inside the catalog directory."""
    root = Path(catalog).resolve().parent
    hashes = load_json(Path(manifest))
    if not isinstance(hashes, dict):
        raise ValueError("hash manifest must be an object")
    if Path(catalog).name not in hashes:
        raise ValueError("catalog absent from hash manifest")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError("manifest digests must be SHA-256 hex strings")
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("manifest path escapes input directory")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected.lower():
            raise ValueError("SHA-256 mismatch: " + name)
    return hashes


def protect_inputs(output, inputs):
    """Reject path, symlink and hard-link aliases before any output write."""
    target = output.resolve()
    for source in inputs:
        source = source.resolve()
        if target == source or (target.exists() and target.samefile(source)):
            raise ValueError("output must not overwrite an input file")


def write_report(output, text):
    """Replace a complete report only after writing and closing a sibling file."""
    target = output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=".arena-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None, *, default_catalog=None, default_judgments=None, default_hashes=None):
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("search", "evaluate"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--catalog", type=Path)
        cmd.add_argument("--hashes", type=Path)
        if command == "search":
            cmd.add_argument("query")
            cmd.add_argument("--limit", type=int, default=10)
            cmd.add_argument("--algorithm", choices=ALGORITHMS, default="bm25")
        else:
            cmd.add_argument("--judgments", type=Path,
                             default=default_judgments or base / "example_judgments.json")
            cmd.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.catalog is None:
        args.catalog = default_catalog or base / "example_catalog.json"
        if args.hashes is None:
            args.hashes = default_hashes
    try:
        verified = verify_inputs(args.catalog, args.hashes) if args.hashes else None
        if args.command == "evaluate" and args.output:
            inputs = [args.catalog, args.judgments]
            if args.hashes:
                inputs += [args.hashes, *(args.catalog.resolve().parent / name for name in verified)]
            protect_inputs(args.output, inputs)
        documents = load_json(args.catalog)
        if not isinstance(documents, list):
            raise ValueError("catalog must be an array of objects")
        if args.command == "search":
            result = Index(documents).rank(args.query, args.limit, args.algorithm)
        else:
            judgments = load_json(args.judgments)
            result = evaluate(documents, judgments)
            result["verified_inputs"] = verified
        # Escapes preserve arbitrary JSON strings without lossy terminal encodings
        # or UTF-8 encoding failures after an existing report has been opened.
        text = json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
        if args.command == "evaluate" and args.output:
            write_report(args.output, text)
        print(text, end="")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
