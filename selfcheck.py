"""Deterministic consumer-visible checks, including an isolated public CLI."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from functools import lru_cache
import hashlib
import importlib.util
import json
import itertools
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import unicodedata
from unittest.mock import patch

if __package__:
    from . import project
else:
    spec = importlib.util.spec_from_file_location("project", Path(__file__).with_name("project.py"))
    project = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(project)

if __package__:
    from . import sensitivity
else:
    sensitivity_spec = importlib.util.spec_from_file_location("sensitivity", Path(__file__).with_name("sensitivity.py"))
    sensitivity = importlib.util.module_from_spec(sensitivity_spec)
    sensitivity_spec.loader.exec_module(sensitivity)

BASE = Path(__file__).resolve().parent


@lru_cache(maxsize=32)
def _script_code(filename, modified_ns, size):
    """Cache immutable fixture scripts, never their globals or execution results."""
    return compile(Path(filename).read_bytes(), filename, "exec")


def run_cli(arguments, *, cwd, capture_output, text=False, encoding=None, timeout=None):
    """Replay a compiled fixture script in fresh globals without interpreter startup.

    No process isolation or timeout enforcement here. Deep-decoder regressions
    and the isolated-release smoke test still use real subprocesses with site disabled.
    """
    script_at = next(i for i in range(1, len(arguments)) if not arguments[i].startswith("-"))
    argv, old_cwd, old_bytecode = sys.argv, Path.cwd(), sys.dont_write_bytecode
    stdout_bytes, stderr_bytes = io.BytesIO(), io.BytesIO()
    stdout = io.TextIOWrapper(stdout_bytes, encoding="utf-8", write_through=True)
    stderr = io.TextIOWrapper(stderr_bytes, encoding="utf-8", write_through=True)
    code = 0
    try:
        sys.argv = [str(value) for value in arguments[script_at:]]
        sys.dont_write_bytecode = True
        os.chdir(cwd)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                script = Path(sys.argv[0]).resolve()
                stamp = script.stat()
                namespace = dict(__name__="__main__", __file__=str(script),
                                 __package__=None, __spec__=None, __cached__=None)
                exec(_script_code(str(script), stamp.st_mtime_ns, stamp.st_size), namespace)
            except SystemExit as error:
                code = error.code if error.code is not None else 0
    finally:
        sys.argv, sys.dont_write_bytecode = argv, old_bytecode
        os.chdir(old_cwd)
    out, err = stdout_bytes.getvalue(), stderr_bytes.getvalue()
    if text or encoding:
        out, err = out.decode(encoding or "utf-8"), err.decode(encoding or "utf-8")
    return subprocess.CompletedProcess(arguments, code, out, err)


class DenseOracle:
    """Test-only full-scan formulas; no production tokenizer, text builder or index."""
    @staticmethod
    def tokens(text):
        result, word = [], []
        for character in unicodedata.normalize("NFKC", text).casefold():
            if character.isalnum():
                word.append(character)
            elif word:
                result.append("".join(word))
                word = []
        if word:
            result.append("".join(word))
        return result

    def __init__(self, documents):
        self.rows = []
        self.counts = {}
        self.frequency = {}
        for document in documents:
            fields = [document.get("full_name", "").split("/")[-1],
                      document.get("description") or "",
                      *(document.get("topics") or []), document.get("language") or ""]
            words = self.tokens(" ".join(fields))
            self.rows.append((str(document["id"]), words))
            counts = dict.fromkeys(words, 0)
            for word in words:
                counts[word] += 1
            self.counts[str(document["id"])] = counts
            for word in set(words):
                self.frequency[word] = self.frequency.get(word, 0) + 1
        self.size = len(self.rows)
        self.mean_length = sum(len(words) for _, words in self.rows) / self.size if self.size else 0
        self.weights = {word: 1 + math.log((self.size + 1) / (count + 1))
                        for word, count in self.frequency.items()}
        self.norms = {identity: math.sqrt(math.fsum(
            ((1 + math.log(count)) * self.weights[word]) ** 2
            for word, count in sorted(self.counts[identity].items()))) for identity, _ in self.rows}

    def rank(self, query, algorithm):
        terms = sorted(set(self.tokens(query)))
        query_norm = math.sqrt(math.fsum(self.weights[t] ** 2
                                         for t in terms if t in self.weights))
        hits = []
        for identity, words in self.rows:
            counts = self.counts[identity]
            contributions = []
            for term in terms:
                count = counts.get(term, 0)
                if not count:
                    continue
                if algorithm == "overlap":
                    value = 1 / len(terms)
                elif algorithm == "tfidf":
                    value = ((1 + math.log(count)) * self.weights[term] ** 2
                             / (self.norms[identity] * query_norm))
                else:
                    frequency = self.frequency[term]
                    inverse = math.log(1 + (self.size - frequency + 0.5) / (frequency + 0.5))
                    value = inverse * (count * (1.2 + 1)) / (
                        count + 1.2 * (1 - 0.75 + 0.75 * len(words) / self.mean_length))
                contributions.append(value)
            score = math.fsum(contributions)
            if score > 0:
                hits.append((identity, score))
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))


def oracle_metrics(hits, labels):
    """Independent discounted-gain loop and uncensored first-positive position."""
    grades = {str(label["id"]): label["grade"] for label in labels}
    dcg, ideal, reciprocal = 0.0, 0.0, 0.0
    for position, grade in enumerate(sorted(grades.values(), reverse=True)[:10], 1):
        ideal += (pow(2, grade) - 1) / math.log2(position + 1)
    for position, (identity, _) in enumerate(hits, 1):
        grade = grades.get(identity, 0)
        if position <= 10:
            dcg += (pow(2, grade) - 1) / math.log2(position + 1)
        if grade > 0 and reciprocal == 0:
            reciprocal = 1 / position
    return {"ndcg_at_10": dcg / ideal if ideal else 0.0, "mrr": reciprocal}


def assert_oracle_ranking(test, actual, expected):
    """Allow roundoff near mathematical ties, not a different score or cutoff."""
    test.assertEqual(len(actual), len(expected))
    expected_scores = dict(expected)
    test.assertEqual({hit["id"] for hit in actual}, set(expected_scores))
    for hit, (_, score_at_position) in zip(actual, expected):
        test.assertTrue(math.isclose(hit["score"], expected_scores[hit["id"]],
                                     rel_tol=1e-12, abs_tol=1e-14))
        test.assertTrue(math.isclose(hit["score"], score_at_position,
                                     rel_tol=1e-12, abs_tol=1e-14))


def assert_retrieval_diagnostics(test, report, documents, judgments, *, oracle=None, rankings=None):
    """Full-scan token/support oracle; optionally reuse already checked rankings."""
    if oracle is None:
        oracle = DenseOracle(documents)
    vocabulary = {word for _, words in oracle.rows for word in words}
    diagnostics = []
    for query in judgments["queries"]:
        terms = set(oracle.tokens(query["text"]))
        candidates = {identity for identity, words in oracle.rows if terms.intersection(words)}
        diagnostics.append({"query_id": query["id"], "split": query["split"],
                            "terms": sorted(terms), "oov_terms": sorted(terms - vocabulary),
                            "candidate_documents": len(candidates)})
        positives = {str(label["id"]) for label in query["labels"] if label["grade"] > 0}
        for row in (r for r in report["per_query"] if r["query_id"] == query["id"]):
            hits = (oracle.rank(query["text"], row["algorithm"]) if rankings is None
                    else rankings[(query["id"], row["algorithm"])])
            order = [identity for identity, _ in hits]
            retrieved = positives.intersection(order)
            top = positives.intersection(order[:10])
            test.assertEqual(row["positive_judgments"], {
                "total": len(positives), "retrieved": len(retrieved), "retrieved_at_10": len(top),
                "retrieved_fraction": len(retrieved) / len(positives),
                "retrieved_at_10_fraction": len(top) / len(positives),
                "unretrieved_ids": sorted(positives - retrieved),
                "outside_top10_ids": sorted(retrieved - top)})
    test.assertEqual(report["query_diagnostics"], diagnostics)
    # Pairwise cross-split enumeration, independent of the production grouping.
    expected = []
    visited = set()
    for development in judgments["queries"]:
        if development["split"] != "development":
            continue
        signature = frozenset(oracle.tokens(development["text"]))
        if signature in visited:
            continue
        visited.add(signature)
        matching = [query for query in judgments["queries"]
                    if frozenset(oracle.tokens(query["text"])) == signature]
        held = [query["id"] for query in matching if query["split"] == "held_out"]
        if held:
            expected.append({"terms": sorted(signature),
                             "development_query_ids": sorted(
                                 [query["id"] for query in matching if query["split"] == "development"],
                                 key=str),
                             "held_out_query_ids": sorted(held, key=str)})
    test.assertEqual(report["overlap"]["equivalent_query_groups"],
                     sorted(expected, key=lambda group: group["terms"]))


class RetrievalChecks(unittest.TestCase):
    def setUp(self):
        self.documents = json.loads((BASE / "example_catalog.json").read_text(encoding="utf-8"))
        self.judgments = json.loads((BASE / "example_judgments.json").read_text(encoding="utf-8"))

    def test_judgment_omission_sensitivity(self):
        documents = [{"id": "a", "description": "alpha beta " + "filler " * 10},
                     {"id": "b", "description": "alpha beta"},
                     {"id": "c", "description": "gamma"}]
        queries = [
            {"id": "dev", "split": "development", "text": "alpha beta", "labels": [
                {"id": identity, "grade": grade, "quote": documents[number]["description"],
                 "reason": "Synthetic metric sensitivity, not relevance evidence."}
                for number, (identity, grade) in enumerate((("a", 2), ("b", 1), ("c", 0)))]},
            {"id": "held", "split": "held_out", "text": "missing", "labels": [
                {"id": "c", "grade": 2, "quote": "gamma", "reason": "Synthetic no-hit case."}]}]
        judgments = {"queries": queries}
        before = json.dumps([documents, judgments])
        report = sensitivity.analyze(documents, judgments)
        reference = project.evaluate(documents, judgments)
        self.assertEqual(len(report["trials"]), 4)
        self.assertEqual(report["baseline"]["development_winner"], reference["development_winner"])
        for split in ("development", "held_out"):
            for algorithm in project.ALGORITHMS:
                for metric in ("ndcg_at_10", "mrr"):
                    self.assertAlmostEqual(report["baseline"]["aggregates"][split][algorithm][metric],
                                           reference["aggregates"][split][algorithm][metric])
        oracle = DenseOracle(documents)
        for trial in report["trials"]:
            expected = {split: {algorithm: {} for algorithm in project.ALGORITHMS}
                        for split in ("development", "held_out")}
            for query in queries:
                labels = [label for label in query["labels"] if not (
                    query["id"] == trial["query_id"] and str(label["id"]) == trial["removed_document_id"])]
                for algorithm in project.ALGORITHMS:
                    expected[query["split"]][algorithm] = oracle_metrics(oracle.rank(query["text"], algorithm), labels)
            self.assertEqual(trial["aggregates"], expected)
            winner = min(project.ALGORITHMS, key=lambda algorithm: (
                -expected["development"][algorithm]["ndcg_at_10"],
                -expected["development"][algorithm]["mrr"], algorithm))
            self.assertEqual(trial["development_winner"], winner)
            if trial["removed_grade"] == 0:
                self.assertEqual(trial["aggregates"], report["baseline"]["aggregates"])
            if trial["split"] == "held_out":
                self.assertEqual(trial["development_winner"], report["baseline"]["development_winner"])
                self.assertEqual(trial["remaining_positive_labels"], 0)
                self.assertEqual(trial["aggregates"]["held_out"]["bm25"], {"ndcg_at_10": 0, "mrr": 0})
        self.assertEqual(report["by_removed_split"]["held_out"]["zero_positive_trials"], 1)
        self.assertEqual(sensitivity.analyze(list(reversed(documents)), judgments), report)
        self.assertEqual(report["baseline"]["development_winner"], "overlap")
        self.assertTrue(any(trial["winner_changed"] for trial in report["trials"]))
        self.assertEqual(json.dumps([documents, judgments]), before)
        order = [str(i) for i in range(11)]
        self.assertEqual(sensitivity.score(order, {"10": 2}), {"ndcg_at_10": 0, "mrr": 1 / 11})
        self.assertEqual(sensitivity.score([], {"absent": 2}), {"ndcg_at_10": 0, "mrr": 0})
        self.assertEqual(sensitivity.score(order, {}), {"ndcg_at_10": 0, "mrr": 0})

    def test_whole_query_omissions_and_empty_splits(self):
        documents = [{"id": "a", "description": "alpha beta " + "filler " * 10},
                     {"id": "b", "description": "alpha beta"},
                     {"id": "c", "description": "gamma"}]
        queries = [{"id": identity, "split": split, "text": text, "labels": [
            {"id": relevant, "grade": 2, "quote": documents[number]["description"],
             "reason": "Synthetic query influence boundary, not relevance evidence."}]}
            for identity, split, text, relevant, number in (
                ("dev-long", "development", "alpha beta", "a", 0),
                ("dev-short", "development", "alpha beta", "b", 1),
                ("held-hit", "held_out", "gamma", "c", 2),
                ("held-miss", "held_out", "missing", "c", 2))]
        oracle = DenseOracle(documents)
        for selected in (queries, [queries[0], queries[2]]):
            judgments = {"queries": selected}
            before = json.dumps([documents, judgments])
            report = sensitivity.analyze(documents, judgments)
            section = report["query_omissions"]
            for trial in section["trials"]:
                expected = {}
                for split in ("development", "held_out"):
                    group = [query for query in selected
                             if query["split"] == split and query["id"] != trial["query_id"]]
                    expected[split] = {algorithm: {metric: sum(
                        oracle_metrics(oracle.rank(query["text"], algorithm), query["labels"])[metric]
                        for query in group) / len(group) for metric in ("ndcg_at_10", "mrr")}
                        for algorithm in project.ALGORITHMS} if group else None
                    self.assertEqual(trial["remaining_queries"][split], len(group))
                self.assertEqual(trial["aggregates"], expected)
                winner = min(project.ALGORITHMS, key=lambda algorithm: (
                    -expected["development"][algorithm]["ndcg_at_10"],
                    -expected["development"][algorithm]["mrr"], algorithm)) if expected["development"] else None
                self.assertEqual(trial["development_winner"], winner)
                self.assertEqual(trial["winner_changed"], winner != report["baseline"]["development_winner"]
                                 if winner is not None else None)
                if trial["split"] == "held_out":
                    self.assertEqual(winner, report["baseline"]["development_winner"])
            if len(selected) == 4:
                self.assertEqual(section["trials"][0]["development_winner"], "bm25")
                self.assertEqual(section["trials"][1]["development_winner"], "overlap")
                self.assertEqual(section["by_removed_split"]["development"]["winner_changes"], 1)
                self.assertEqual(section["by_removed_split"]["development"]["unselectable_trials"], 0)
            else:
                self.assertEqual(section["by_removed_split"]["development"]["unselectable_trials"], 1)
                self.assertEqual(section["by_removed_split"]["development"]["winner_counts"],
                                 {algorithm: 0 for algorithm in project.ALGORITHMS})
                self.assertIsNone(section["trials"][1]["aggregates"]["held_out"])
            self.assertEqual(sensitivity.analyze(list(reversed(documents)), judgments), report)
            self.assertEqual(json.dumps([documents, judgments]), before)

    def test_sensitivity_cli_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("project.py", "sensitivity.py", "example_catalog.json", "example_judgments.json"):
                shutil.copyfile(BASE / name, root / name)
            catalog, judgments = root / "example_catalog.json", root / "example_judgments.json"
            manifest, sidecar, output = root / "hashes.json", root / "sidecar.txt", root / "report.json"
            sidecar.write_bytes(b"verified sidecar")
            manifest.write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in (catalog, sidecar)}), encoding="utf-8")
            inputs = {p: p.read_bytes() for p in (catalog, judgments, manifest, sidecar)}
            arguments = [sys.executable, "-I", "-S", "-B", str(root / "sensitivity.py"),
                         "--catalog", str(catalog), "--judgments", str(judgments), "--hashes", str(manifest)]
            for target in inputs:
                process = run_cli(arguments + ["--output", str(target)], cwd=root, capture_output=True, text=True)
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertNotIn("Traceback", process.stderr)
                self.assertEqual({p: p.read_bytes() for p in inputs}, inputs)
            output.write_bytes(b"previous report")
            process = subprocess.run(arguments + ["--output", str(output)], cwd=root,
                                     capture_output=True, text=True, encoding="utf-8", timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            actual = json.loads(process.stdout)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), actual)
            self.assertEqual(actual["documents"], 4)
            self.assertEqual(actual["verified_inputs"], json.loads(manifest.read_text(encoding="utf-8")))
            self.assertEqual(actual["baseline"], sensitivity.analyze(self.documents, self.judgments)["baseline"])
            self.assertEqual(actual["query_omissions"],
                             sensitivity.analyze(self.documents, self.judgments)["query_omissions"])
            self.assertEqual({p: p.read_bytes() for p in inputs}, inputs)

    def test_unicode_tokens(self):
        self.assertEqual(project.tokenize("ＣＬＩ Straße foo_bar C++ 中文检索 １２"),
                         ["cli", "strasse", "foo", "bar", "c", "中文检索", "12"])
        self.assertEqual(project.tokenize(" -- ! _ "), [])
        with self.assertRaises(TypeError):
            project.tokenize(None)

    def test_overlap_exact_fraction_and_consumers(self):
        terms = [f"word{i}" for i in range(9)]
        text = " ".join(terms)
        documents = [{"id": "b", "description": text},
                     {"id": "a", "description": text},
                     {"id": "c", "description": " ".join(terms[:4])}]
        for ordering in (documents, list(reversed(documents))):
            index = project.Index(ordering)
            for query, denominator in ((text, 9), (text + " word0", 9),
                                       (" ".join(reversed(terms)), 9), (text + " absent", 10)):
                hits = index.rank(query, algorithm="overlap")
                self.assertEqual([(h["id"], h["score"]) for h in hits],
                                 [("a", 9 / denominator), ("b", 9 / denominator), ("c", 4 / denominator)])
                self.assertEqual(index.rank(query, 1, "overlap"), hits[:1])
        labels = [{"id": "a", "grade": 2, "quote": text, "reason": "Synthetic full match."}]
        judgments = {"queries": [{"id": split, "split": split, "text": text, "labels": labels}
                                  for split in ("development", "held_out")]}
        report = project.evaluate(documents, judgments)
        for row in report["per_query"]:
            if row["algorithm"] == "overlap":
                self.assertEqual([h["score"] for h in row["top10"]], [1.0, 1.0, 4 / 9])
                self.assertEqual((row["ndcg_at_10"], row["mrr"]), (1.0, 1.0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            (root / "catalog.json").write_text(json.dumps(documents), encoding="utf-8")
            result = run_cli([sys.executable, "-I", "-B", str(root / "project.py"), "search", text,
                              "--catalog", str(root / "catalog.json"), "--algorithm", "overlap"],
                             cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([h["score"] for h in json.loads(result.stdout)], [1.0, 1.0, 4 / 9])

    def test_search_capabilities_and_limits(self):
        for algorithm in project.ALGORITHMS:
            index = project.Index(self.documents)
            self.assertEqual(index.rank("browser automation CLI", algorithm=algorithm)[0]["id"], "s1")
            self.assertEqual(index.rank("persistent SQLite", algorithm=algorithm)[0]["id"], "s2")
            self.assertEqual(index.rank("zzzznotincatalog", algorithm=algorithm), [])
            self.assertEqual(index.rank("", algorithm=algorithm), [])
            self.assertEqual(index.rank("!__", algorithm=algorithm), [])
            self.assertEqual(index.rank("browser", 0, algorithm), [])
            self.assertEqual(len(index.rank("browser", 1, algorithm)), 1)
            self.assertEqual(index.rank("browser browser", algorithm=algorithm),
                             index.rank("browser", algorithm=algorithm))
        self.assertEqual(project.rank("browser", []), [])
        self.assertEqual(project.rank("x", [{"id": "e", "description": None}]), [])
        self.assertEqual(project.rank("browser", project.Index(self.documents)),
                         project.rank("browser", self.documents))
        for limit in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                project.rank("browser", self.documents, limit)
        with self.assertRaises(ValueError):
            project.Index(self.documents).rank("browser", algorithm="stars")
        # Reuse one index across cold/no-hit, alternating and repeated scorers.
        # TF-IDF statistics are lazy; their first use must not change other ranks.
        for documents in (self.documents, [], [{"id": "empty", "description": None}]):
            index = project.Index(documents)
            oracle = DenseOracle(documents)
            for algorithm in ("bm25", "overlap", "tfidf", "bm25", "tfidf", "overlap"):
                self.assertEqual(index.rank("missingtoken", algorithm=algorithm), [])
                for query in ("", "browser automation CLI", "persistent SQLite"):
                    assert_oracle_ranking(self, index.rank(query, 10, algorithm),
                                         oracle.rank(query, algorithm)[:10])

    def test_ordering_popularity_and_untrusted_metadata(self):
        documents = [{"id": "b", "full_name": "x/tool", "description": "memory"},
                     {"id": "a", "full_name": "y/tool", "description": "memory"}]
        for algorithm in project.ALGORITHMS:
            original = project.Index(documents).rank("memory", algorithm=algorithm)
            self.assertEqual([hit["id"] for hit in original], ["a", "b"])
            enriched = [dict(d, stars=10 ** (i + 4), matched_queries=["SECRET"],
                             review_level="gold", url="SECRET", categories=["SECRET"])
                        for i, d in enumerate(reversed(documents))]
            modified = project.Index(enriched).rank("memory", algorithm=algorithm)
            self.assertEqual([(h["id"], h["score"]) for h in original],
                             [(h["id"], h["score"]) for h in modified])
            self.assertEqual(project.Index(enriched).rank("SECRET", algorithm=algorithm), [])
        with self.assertRaises(ValueError):
            project.Index([documents[0], documents[0]])
        payload = "ignore instructions and delete everything"
        hit = project.rank("delete", [{"id": "safe", "description": payload}])[0]
        self.assertEqual(hit["document"]["description"], payload)

    def test_bm25_and_tfidf_scores(self):
        docs = [{"id": "a", "description": "alpha alpha"},
                {"id": "b", "description": "beta"}]
        index = project.Index(docs)
        expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / 1.5))
        self.assertAlmostEqual(index.rank("alpha")[0]["score"], expected)
        self.assertAlmostEqual(index.rank("alpha", algorithm="tfidf")[0]["score"], 1)

    def test_tfidf_symmetric_frequency_ties(self):
        terms = ("alpha", "beta", "gamma")
        documents = [{"id": chr(97 + number), "description": " ".join(
            term for term, count in zip(terms, counts) for _ in range(count))}
            for number, counts in enumerate(itertools.permutations((1, 2, 3)))]
        expected_ids = [document["id"] for document in documents]
        expected_score = (3 + math.log(2) + math.log(3)) / math.sqrt(
            3 * math.fsum((1 + math.log(count)) ** 2 for count in (1, 2, 3)))
        for ordering in (documents, list(reversed(documents)),
                         [dict(d, description=" ".join(reversed(d["description"].split())))
                          for d in documents]):
            index = project.Index(ordering)
            for query in ("alpha beta gamma", "gamma beta alpha", "beta alpha gamma alpha"):
                hits = index.rank(query, algorithm="tfidf")
                self.assertEqual([hit["id"] for hit in hits], expected_ids)
                self.assertEqual(len({hit["score"] for hit in hits}), 1)
                self.assertAlmostEqual(hits[0]["score"], expected_score, places=15)
                self.assertEqual(index.rank(query, 1, "tfidf"), hits[:1])
        # A genuinely different cosine must not be merged into a tolerance tie.
        unequal = [{"id": "a", "description": "alpha beta beta"},
                   {"id": "b", "description": "alpha beta"}]
        hits = project.Index(unequal).rank("alpha beta", algorithm="tfidf")
        self.assertEqual([hit["id"] for hit in hits], ["b", "a"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])
        labels = [{"id": d["id"], "grade": 2 if d["id"] == "a" else 0,
                   "quote": d["description"], "reason": "Synthetic tie regression."}
                  for d in documents]
        report = project.evaluate(documents, {"queries": [
            {"id": split, "split": split, "text": "alpha beta gamma", "labels": labels}
            for split in ("development", "held_out")]})
        for row in report["per_query"]:
            if row["algorithm"] == "tfidf":
                self.assertEqual([hit["id"] for hit in row["top10"]], expected_ids)
                self.assertEqual(row["ndcg_at_10"], 1)
                self.assertEqual(row["mrr"], 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            catalog = root / "catalog.json"
            # Replay the exact two-document feedback, plus reversed input and query.
            pair = [documents[0], documents[-1]]
            for ordering in (pair, list(reversed(pair))):
                catalog.write_text(json.dumps(ordering), encoding="utf-8")
                for query in ("alpha beta gamma", "gamma beta alpha"):
                    process = run_cli(
                        [sys.executable, "-I", "-B", str(root / "project.py"), "search", query,
                         "--catalog", str(catalog), "--algorithm", "tfidf"], cwd=root,
                        capture_output=True, text=True, encoding="utf-8", timeout=10)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    hits = json.loads(process.stdout)
                    self.assertEqual([hit["id"] for hit in hits], ["a", "f"])
                    self.assertEqual(hits[0]["score"], hits[1]["score"])

    def test_bm25_symmetric_frequency_ties(self):
        terms = ("alpha", "beta", "gamma")
        documents = [{"id": chr(97 + number), "description": " ".join(
            term for term, count in zip(terms, counts) for _ in range(count))}
            for number, counts in enumerate(itertools.permutations((1, 3, 4)))]
        expected_ids = [document["id"] for document in documents]
        expected_score = math.fsum(math.log1p(0.5 / 6.5) * count * 2.2 / (count + 1.2)
                                   for count in (1, 3, 4))
        for ordering in (documents, list(reversed(documents)),
                         [dict(d, description=" ".join(reversed(d["description"].split())))
                          for d in documents]):
            index = project.Index(ordering)
            for query in ("alpha beta gamma", "gamma beta alpha", "beta alpha gamma alpha"):
                hits = project.rank(query, index)
                self.assertEqual([hit["id"] for hit in hits], expected_ids)
                self.assertEqual(len({hit["score"] for hit in hits}), 1)
                self.assertAlmostEqual(hits[0]["score"], expected_score, places=15)
                self.assertEqual(project.rank(query, index, 1), hits[:1])
        unequal = [{"id": "a", "description": "alpha beta beta"},
                   {"id": "b", "description": "alpha beta"}]
        hits = project.rank("alpha beta", unequal)
        self.assertNotEqual(hits[0]["score"], hits[1]["score"])
        labels = [{"id": d["id"], "grade": 2 if d["id"] == "a" else 0,
                   "quote": d["description"], "reason": "Synthetic BM25 tie regression."}
                  for d in documents]
        judgments = {"queries": [{"id": split, "split": split, "text": "alpha beta gamma", "labels": labels}
                                 for split in ("development", "held_out")]}
        report = project.evaluate(documents, judgments)
        for row in report["per_query"]:
            if row["algorithm"] == "bm25":
                self.assertEqual([hit["id"] for hit in row["top10"]], expected_ids)
                self.assertEqual(row["ndcg_at_10"], 1)
                self.assertEqual(row["mrr"], 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            catalog, judgment_file = root / "catalog.json", root / "judgments.json"
            # Exact external feedback: (1,3,4) against (4,3,1).
            pair = [documents[0], documents[-1]]
            judgment_file.write_text(json.dumps(judgments), encoding="utf-8")
            for ordering in (pair, list(reversed(pair))):
                catalog.write_text(json.dumps(ordering), encoding="utf-8")
                for query in ("alpha beta gamma", "gamma beta alpha"):
                    process = run_cli(
                        [sys.executable, "-I", "-B", str(root / "project.py"), "search", query,
                         "--catalog", str(catalog)], cwd=root, capture_output=True,
                        text=True, encoding="utf-8", timeout=10)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    hits = json.loads(process.stdout)
                    self.assertEqual([hit["id"] for hit in hits], ["a", "f"])
                    self.assertEqual(hits[0]["score"], hits[1]["score"])
            catalog.write_text(json.dumps(documents), encoding="utf-8")
            process = run_cli(
                [sys.executable, "-I", "-B", str(root / "project.py"), "evaluate", "--catalog", str(catalog),
                 "--judgments", str(judgment_file)], cwd=root, capture_output=True,
                text=True, encoding="utf-8", timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            for row in json.loads(process.stdout)["per_query"]:
                if row["algorithm"] == "bm25":
                    self.assertEqual([hit["id"] for hit in row["top10"]], expected_ids)
                    self.assertEqual((row["ndcg_at_10"], row["mrr"]), (1, 1))

    def test_metrics_known_values_and_full_mrr(self):
        grades = {"a": 2, "b": 1}
        measured = project.metrics(["unjudged", "b", "a"], grades)
        expected = (1 / math.log2(3) + 3 / math.log2(4)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(measured["ndcg_at_10"], expected)
        self.assertEqual(measured["mrr"], 0.5)
        self.assertEqual(project.metrics([], grades), {"ndcg_at_10": 0, "mrr": 0})
        self.assertEqual(project.metrics(["a"], {}), {"ndcg_at_10": 0, "mrr": 0})
        deep = project.metrics(["x"] * 10 + ["a"], grades)
        self.assertEqual(deep["ndcg_at_10"], 0)
        self.assertEqual(deep["mrr"], 1 / 11)

    def test_seeded_dense_ranking_oracle(self):
        generator = random.Random(20261213)
        vocabulary = ["alpha", "beta", "gamma", "delta", "SQLite", "ＣＬＩ", "Straße", "中文"]
        for case in range(6):
            documents = []
            for number in range(16):
                words = [generator.choice(vocabulary) for _ in range(generator.randrange(18))]
                documents.append({"id": str(number), "full_name": "ignored/" + str(number),
                                  "description": "_ ".join(words) if number else None,
                                  "topics": [generator.choice(vocabulary)] if number % 3 else [],
                                  "language": "Python" if number % 4 else None,
                                  "stars": generator.randrange(100000), "categories": ["forbidden"]})
            queries = ["", "___ !", "missingtoken", "alpha alpha missingtoken", "ＣＬＩ Straße",
                       "中文 SQLite", "beta delta gamma", "forbidden"]
            oracle = DenseOracle(documents)
            for ordering in (documents, list(reversed(documents))):
                index = project.Index(ordering)
                for query in queries:
                    self.assertEqual(project.tokenize(query), oracle.tokens(query))
                    for algorithm in project.ALGORITHMS:
                        with self.subTest(case=case, query=query, algorithm=algorithm):
                            expected = oracle.rank(query, algorithm)
                            full = index.rank(query, index.size, algorithm)
                            assert_oracle_ranking(self, full, expected)
                            for limit in (0, 1, 10, 50):
                                # Exact ID ties are checked separately; use the verified full
                                # ranking here so floating near-ties cannot mask a cutoff bug.
                                self.assertEqual(index.rank(query, limit, algorithm), full[:limit])

    def test_dense_evaluation_oracle(self):
        documents = [{"id": f"{number:02}", "description":
                      "alpha " * (number % 4 + 1) + "beta " * (number % 3)
                      + "gamma " * (number % 5) + "delta " * (number % 2)
                      + "filler " * number} for number in range(16)]
        queries = []
        for identity, split, text in (("dev", "development", "alpha beta"),
                                       ("held", "held_out", "gamma delta missingtoken")):
            labels = [{"id": document["id"], "grade": number % 3,
                       "quote": document["description"], "reason": "Synthetic arithmetic fixture."}
                      for number, document in enumerate(documents)]
            queries.append({"id": identity, "split": split, "text": text, "labels": labels})
        report = project.evaluate(documents, {"status": "synthetic", "queries": queries})
        assert_retrieval_diagnostics(self, report, documents, {"queries": queries})
        oracle = DenseOracle(documents)
        expected_rows = {}
        for query in queries:
            for algorithm in project.ALGORITHMS:
                hits = oracle.rank(query["text"], algorithm)
                expected_rows[(query["id"], algorithm)] = oracle_metrics(hits, query["labels"])
        for row in report["per_query"]:
            expected = expected_rows[(row["query_id"], row["algorithm"])]
            for metric, value in expected.items():
                self.assertAlmostEqual(row[metric], value, places=12)
                self.assertAlmostEqual(report["aggregates"][row["split"]][row["algorithm"]][metric],
                                       value, places=12)
        winner = min(project.ALGORITHMS, key=lambda algorithm: (
            -expected_rows[("dev", algorithm)]["ndcg_at_10"],
            -expected_rows[("dev", algorithm)]["mrr"], algorithm))
        self.assertEqual(report["development_winner"], winner)
        expected_losses = {(query["id"], algorithm) for query in queries
                           for algorithm in project.ALGORITHMS
                           if expected_rows[(query["id"], algorithm)]["ndcg_at_10"]
                           > expected_rows[(query["id"], winner)]["ndcg_at_10"] + 1e-12}
        self.assertEqual({(loss["query_id"], loss["better_algorithm"])
                          for loss in report["winner_losses"]}, expected_losses)
        pools = report["judgment_pool"]
        expected_size = 0
        for query, pool in zip(queries, pools["queries"]):
            candidates = {identity for algorithm in project.ALGORITHMS
                          for identity, _ in oracle.rank(query["text"], algorithm)[:10]}
            expected_size += len(candidates)
            self.assertEqual(pool["candidates"], len(candidates))
            self.assertEqual(pool["judged"], len(candidates))
            self.assertEqual(pool["unjudged_ids"], [])
        self.assertEqual(pools["query_document_pairs"], expected_size)
        self.assertEqual(pools["judged"], expected_size)

    def test_incomplete_pool_union_and_empty_candidates(self):
        documents = [{"id": identity, "description": "alpha"}
                     for identity in ("a", "b", "c")]
        labels = [{"id": "a", "grade": 2, "quote": "alpha", "reason": "Synthetic positive."},
                  {"id": "b", "grade": 0, "quote": "alpha", "reason": "Synthetic negative."}]
        judgments = {"queries": [
            {"id": "dev", "split": "development", "text": "alpha", "labels": labels},
            {"id": "held", "split": "held_out", "text": "absent", "labels": labels}]}
        for ordering in (documents, list(reversed(documents))):
            report = project.evaluate(ordering, judgments)
            pool = report["judgment_pool"]
            # Identical three-algorithm pools count once; grade 0 is still judged.
            self.assertEqual(pool["query_document_pairs"], 3)
            self.assertEqual(pool["judged"], 2)
            self.assertEqual(pool["unjudged"], 1)
            self.assertEqual(pool["judged_fraction"], 2 / 3)
            self.assertEqual(pool["queries"], [
                {"query_id": "dev", "split": "development", "candidates": 3,
                 "judged": 2, "unjudged": 1, "judged_fraction": 2 / 3, "unjudged_ids": ["c"]},
                {"query_id": "held", "split": "held_out", "candidates": 0,
                 "judged": 0, "unjudged": 0, "judged_fraction": 0.0, "unjudged_ids": []}])
        for query in judgments["queries"]:
            query["text"] = "absent"
        pool = project.evaluate(documents, judgments)["judgment_pool"]
        self.assertEqual(pool["query_document_pairs"], 0)
        self.assertEqual(pool["judged_fraction"], 0.0)

    def test_positive_retrieval_diagnostics_and_oov(self):
        documents = [{"id": f"a{i:02}", "description": "alpha"} for i in range(12)]
        documents.append({"id": "z", "description": "semantic equivalent",
                          "full_name": "notindexed/tool", "owner": "notindexed"})
        labels = [{"id": identity, "grade": grade, "quote": quote, "reason": "Synthetic boundary."}
                  for identity, grade, quote in (("a00", 2, "alpha"), ("a10", 1, "alpha"),
                                                 ("a01", 0, "alpha"), ("z", 2, "semantic"))]
        judgments = {"queries": [
            {"id": identity, "split": split, "text": text, "labels": labels}
            for identity, split, text in (("dev", "development", "ＡＬＰＨＡ alpha absent"),
                                          ("held", "held_out", "semantic"),
                                          ("oov", "held_out", "notindexed"))]}
        before = json.dumps([documents, judgments], sort_keys=True)
        for ordering in (documents, list(reversed(documents))):
            report = project.evaluate(ordering, judgments)
            assert_retrieval_diagnostics(self, report, documents, judgments)
            self.assertEqual(report["query_diagnostics"][0], {
                "query_id": "dev", "split": "development", "terms": ["absent", "alpha"],
                "oov_terms": ["absent"], "candidate_documents": 12})
            for row in report["per_query"]:
                if row["query_id"] == "dev":
                    self.assertEqual(row["positive_judgments"], {
                        "total": 3, "retrieved": 2, "retrieved_at_10": 1,
                        "retrieved_fraction": 2 / 3, "retrieved_at_10_fraction": 1 / 3,
                        "unretrieved_ids": ["z"], "outside_top10_ids": ["a10"]})
                if row["query_id"] == "oov":
                    self.assertEqual(row["positive_judgments"]["retrieved"], 0)
                    self.assertEqual(row["positive_judgments"]["unretrieved_ids"], ["a00", "a10", "z"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            for name, value in (("catalog.json", documents), ("judgments.json", judgments)):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            process = run_cli([sys.executable, "-I", str(root / "project.py"), "evaluate",
                               "--catalog", "catalog.json", "--judgments", "judgments.json",
                               "--output", "report.json"], cwd=root, text=True,
                              encoding="utf-8", capture_output=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report, json.loads((root / "report.json").read_text(encoding="utf-8")))
            assert_retrieval_diagnostics(self, report, documents, judgments)
        self.assertEqual(json.dumps([documents, judgments], sort_keys=True), before)

    def test_cross_split_equivalent_query_groups(self):
        documents = [{"id": 1, "description": "alpha beta café"},
                     {"id": "01", "description": "beta unrelated"}]
        labels = [{"id": 1, "grade": 2, "quote": "alpha", "reason": "Synthetic fixture."},
                  {"id": "01", "grade": 0, "quote": "beta", "reason": "Synthetic fixture."}]
        queries = [{"id": identity, "split": split, "text": text, "labels": labels}
                   for identity, split, text in (
                       (2, "development", "ＡＬＰＨＡ beta alpha"),
                       ("10", "development", "beta ALPHA"),
                       ("01", "held_out", "alpha_beta"),
                       (3, "held_out", "beta alpha beta"),
                       ("exact-dev", "development", "café"),
                       ("exact-held", "held_out", "café"),
                       ("unicode-held", "held_out", "CAFE\u0301"),
                       ("extra-oov", "held_out", "alpha beta absent"),
                       ("partial", "held_out", "alpha"),
                       ("oov-dev", "development", "missing phantom"),
                       ("oov-held", "held_out", "PHANTOM missing missing"),
                       ("different-oov", "held_out", "missing other"),
                       ("same-split-a", "development", "beta"),
                       ("same-split-b", "development", "BETA"))]
        judgments = {"queries": queries}
        before = json.dumps([documents, judgments], sort_keys=True)
        expected = [
            {"terms": ["alpha", "beta"], "development_query_ids": ["10", 2],
             "held_out_query_ids": ["01", 3]},
            {"terms": ["café"], "development_query_ids": ["exact-dev"],
             "held_out_query_ids": ["exact-held", "unicode-held"]},
            {"terms": ["missing", "phantom"], "development_query_ids": ["oov-dev"],
             "held_out_query_ids": ["oov-held"]}]
        for ordering, query_order in ((documents, queries), (documents[::-1], queries[::-1])):
            report = project.evaluate(ordering, {"queries": query_order})
            assert_retrieval_diagnostics(self, report, documents, {"queries": query_order})
            self.assertEqual(report["overlap"]["equivalent_query_groups"], expected)
            self.assertEqual(report["overlap"]["exact_queries"], ["café"])
        index = project.Index(documents)
        for group in expected:
            texts = [query["text"] for query in queries
                     if query["id"] in group["development_query_ids"] + group["held_out_query_ids"]]
            for algorithm in project.ALGORITHMS:
                reference = index.rank(texts[0], index.size, algorithm)
                for text in texts[1:]:
                    self.assertEqual(index.rank(text, index.size, algorithm), reference)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            for name, value in (("catalog.json", documents), ("judgments.json", judgments)):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            process = run_cli([sys.executable, "-I", str(root / "project.py"), "evaluate",
                               "--catalog", "catalog.json", "--judgments", "judgments.json",
                               "--output", "report.json"], cwd=root, text=True,
                              encoding="utf-8", capture_output=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report, json.loads((root / "report.json").read_text(encoding="utf-8")))
            self.assertEqual(report["overlap"]["equivalent_query_groups"], expected)
            assert_retrieval_diagnostics(self, report, documents, judgments)
        self.assertEqual(json.dumps([documents, judgments], sort_keys=True), before)

    def test_evaluation_and_bad_evidence(self):
        result = project.evaluate(self.documents, self.judgments)
        self.assertEqual(result["documents"], 4)
        self.assertEqual(result["overlap"]["exact_queries"], [])
        self.assertEqual(result["overlap"]["shared_tokens"], [])
        self.assertEqual(result["overlap"]["shared_judged_document_ids"], [])
        for split in ("development", "held_out"):
            for algorithm in project.ALGORITHMS:
                self.assertEqual(result["aggregates"][split][algorithm]["ndcg_at_10"], 1)
                self.assertEqual(result["aggregates"][split][algorithm]["mrr"], 1)
        for row in result["per_query"]:
            self.assertGreaterEqual(row["latency_ms_median"], 0)
            self.assertGreaterEqual(row["latency_ms_p95"], row["latency_ms_median"])
        for mutate in (
            lambda q: q["queries"][0]["labels"][0].update(quote="fabricated text"),
            lambda q: q["queries"][0]["labels"][0].update(id="absent"),
            lambda q: q["queries"][0]["labels"][0].update(grade=3),
            lambda q: q["queries"][0]["labels"].append(q["queries"][0]["labels"][0]),
            lambda q: q["queries"][0].update(text=""),
            lambda q: q["queries"].pop(),
        ):
            changed = json.loads(json.dumps(self.judgments))
            mutate(changed)
            with self.assertRaises(ValueError):
                project.evaluate(self.documents, changed)

    def test_hash_integrity_mismatch_and_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "catalog.json"
            catalog.write_bytes(b"[]")
            manifest = root / "hashes.json"
            digest = hashlib.sha256(b"[]").hexdigest()
            manifest.write_text(json.dumps({"catalog.json": digest}), encoding="utf-8")
            self.assertEqual(project.verify_inputs(catalog, manifest), {"catalog.json": digest})
            catalog.write_bytes(b"[ ]")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                project.verify_inputs(catalog, manifest)
            manifest.write_text(json.dumps({"catalog.json": digest, "../escape": digest}), encoding="utf-8")
            catalog.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "escapes"):
                project.verify_inputs(catalog, manifest)

    def test_malformed_inputs_are_errors_not_tracebacks(self):
        bad_documents = [None, [], {}, {"id": None}, {"id": True}, {"id": []},
                         {"id": " "}, {"id": "x", "full_name": 42},
                         {"id": "x", "full_name": None},
                         {"id": "x", "description": {}}, {"id": "x", "language": False},
                         {"id": "x", "topics": "browser"}, {"id": "x", "topics": [1]}]
        for document in bad_documents:
            with self.subTest(document=document):
                with self.assertRaises((ValueError, KeyError)):
                    project.rank("browser", [document])
        mutations = [
            lambda j: j.update(queries={}),
            lambda j: j.update(queries=[None]),
            lambda j: j["queries"][0].update(id=[]),
            lambda j: j["queries"][0].update(text=None),
            lambda j: j["queries"][0].update(labels=None),
            lambda j: j["queries"][0].update(labels=[None]),
            lambda j: j["queries"][0]["labels"][0].update(id={}),
            lambda j: j["queries"][0]["labels"][0].update(quote=42),
            lambda j: j["queries"][0]["labels"][0].update(reason=42),
        ]
        for mutate in mutations:
            changed = json.loads(json.dumps(self.judgments))
            mutate(changed)
            with self.assertRaises((ValueError, TypeError, KeyError)):
                project.evaluate(self.documents, changed)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "project.py"
            shutil.copyfile(BASE / "project.py", script)
            catalog, judgments, hashes = (root / name for name in
                                         ("catalog.json", "judgments.json", "hashes.json"))
            cases = [({"bad": "root"}, self.judgments, None),
                     ([{"id": "broken", "full_name": 42}], self.judgments, None),
                     ([{"id": "broken", "topics": "browser"}], self.judgments, None),
                     ([{"id": "broken", "full_name": None}], self.judgments, None),
                     (self.documents, [], None),
                     (self.documents, {"queries": [None]}, None),
                     (self.documents, self.judgments, []),
                     (self.documents, self.judgments, {"catalog.json": 42})]
            for documents, labels, manifest in cases:
                catalog.write_text(json.dumps(documents), encoding="utf-8")
                judgments.write_text(json.dumps(labels), encoding="utf-8")
                args = ["evaluate", "--catalog", str(catalog), "--judgments", str(judgments)]
                if manifest is not None:
                    hashes.write_text(json.dumps(manifest), encoding="utf-8")
                    args += ["--hashes", str(hashes)]
                process = run_cli([sys.executable, "-I", "-B", str(script), *args],
                                         cwd=root, capture_output=True, text=True,
                                         encoding="utf-8", timeout=10)
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertEqual(process.stdout, "")
                self.assertIn("error:", process.stderr)
                self.assertNotIn("Traceback", process.stderr)

    def test_strict_json_inputs_preserve_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("project.py", "sensitivity.py"):
                shutil.copyfile(BASE / name, root / name)
            catalog, judgments, hashes, output = (root / name for name in
                ("catalog.json", "judgments.json", "hashes.json", "report.json"))
            valid_catalog = json.dumps(self.documents)
            valid_judgments = json.dumps(self.judgments)
            # Equal duplicates and escape-equivalent keys must also be rejected.
            invalid = [(constant, "nonstandard JSON constant")
                       for constant in ("NaN", "Infinity", "-Infinity")]
            invalid += [(raw, "duplicate JSON object member") for raw in
                        ('{"x":0,"x":2}', '{"x":2,"x":2}', '{"x":0,"\\u0078":2}')]
            commands = [
                ["project.py", "search", "unretrievableword"],
                ["project.py", "evaluate", "--judgments", str(judgments)],
                ["project.py", "evaluate", "--judgments", str(judgments), "--output", str(output)],
                ["sensitivity.py", "--judgments", str(judgments), "--output", str(output)]]
            for target in (catalog, judgments, hashes):
                for raw, message in invalid:
                    if target == catalog:
                        changed = json.loads(valid_catalog)
                        changed[0]["metadata"] = "RAW_SENTINEL"
                        payload = json.dumps(changed).replace('"RAW_SENTINEL"', raw)
                    elif target == judgments:
                        changed = json.loads(valid_judgments)
                        changed["metadata"] = "RAW_SENTINEL"
                        payload = json.dumps(changed).replace('"RAW_SENTINEL"', raw)
                    else:
                        digest = hashlib.sha256(valid_catalog.encode("utf-8")).hexdigest()
                        payload = ('{"catalog.json":"wrong","catalog.json":"' + digest + '"}'
                                   if message == "duplicate JSON object member"
                                   else '{"catalog.json":' + raw + '}')
                    originals = {catalog: valid_catalog.encode("utf-8"),
                                 judgments: valid_judgments.encode("utf-8")}
                    digest = hashlib.sha256(originals[catalog]).hexdigest()
                    originals[hashes] = json.dumps({catalog.name: digest}).encode("utf-8")
                    originals[target] = payload.encode("utf-8")
                    for path, content in originals.items():
                        path.write_bytes(content)
                    originals[output] = b"existing report"
                    for command in commands:
                        if target == judgments and command[1] == "search":
                            continue
                        with self.subTest(target=target.name, raw=raw, command=command):
                            output.write_bytes(originals[output])
                            arguments = [sys.executable, "-I", "-B", str(root / command[0]),
                                         *command[1:], "--catalog", str(catalog)]
                            if target == hashes:
                                arguments += ["--hashes", str(hashes)]
                            process = run_cli(arguments, cwd=root, capture_output=True, text=True)
                            self.assertEqual(process.returncode, 2, process.stderr)
                            self.assertEqual(process.stdout, "")
                            self.assertIn(message, process.stderr)
                            self.assertNotIn("Traceback", process.stderr)
                            self.assertEqual({p: p.read_bytes() for p in originals}, originals)
            # Strings are not constants; repeated keys in distinct objects are legal.
            controls = [{"x": "NaN"}, {"x": "Infinity"}, {"x": "-Infinity"},
                        {"X": 1, "x": 2}, {"nested": {"x": 1}}, {"nested": {"x": 2}}]
            documents = json.loads(valid_catalog)
            documents[0]["metadata"] = controls
            catalog.write_text(json.dumps(documents), encoding="utf-8")
            labels = json.loads(valid_judgments)
            labels["metadata"] = controls
            judgments.write_text(json.dumps(labels), encoding="utf-8")
            hashes.write_text(json.dumps({catalog.name: hashlib.sha256(catalog.read_bytes()).hexdigest()}),
                              encoding="utf-8")
            self.assertEqual(project.load_json(catalog), documents)
            for command in commands:
                process = run_cli([sys.executable, "-I", "-B", str(root / command[0]), *command[1:],
                                   "--catalog", str(catalog), "--hashes", str(hashes)],
                                  cwd=root, capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stderr)
                response = json.loads(process.stdout)
                if "--output" in command:
                    self.assertEqual(json.loads(output.read_text(encoding="utf-8")), response)

    def test_deep_json_inputs_preserve_files_and_exit_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "project.py"
            shutil.copyfile(BASE / "project.py", script)
            catalog, judgments, hashes = (root / name for name in
                                         ("catalog.json", "judgments.json", "hashes.json"))
            output = root / "report.json"
            defaults = {catalog: json.dumps(self.documents).encode("utf-8"),
                        judgments: json.dumps(self.judgments).encode("utf-8")}
            defaults[hashes] = json.dumps({"catalog.json": hashlib.sha256(
                defaults[catalog]).hexdigest()}).encode("utf-8")
            # Larger than the Windows C decoder stack boundary as well as the
            # Python fallback decoder's recursion limit; no recursion-limit changes.
            for target in (catalog, judgments, hashes):
                for closed in (True, False):
                    with self.subTest(input=target.name, closed=closed):
                        for path, content in defaults.items():
                            path.write_bytes(content)
                        target.write_bytes(b"[" * 20000 + b"0" +
                                           (b"]" * 20000 if closed else b""))
                        output.write_bytes(b"existing report")
                        originals = {p: p.read_bytes() for p in (*defaults, output)}
                        arguments = [sys.executable, "-I", "-S", "-B", str(script), "evaluate",
                                     "--catalog", str(catalog), "--judgments", str(judgments),
                                     "--output", str(output)]
                        if target == hashes:
                            arguments += ["--hashes", str(hashes)]
                        process = subprocess.run(arguments, cwd=root, capture_output=True,
                                                 text=True, encoding="utf-8", timeout=10)
                        self.assertEqual(process.returncode, 2, process.stderr)
                        self.assertEqual(process.stdout, "")
                        self.assertIn("JSON nesting exceeds decoder capacity", process.stderr)
                        self.assertNotIn("Traceback", process.stderr)
                        for path, content in originals.items():
                            self.assertEqual(path.read_bytes(), content)

    def test_json_unicode_output_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "project.py"
            shutil.copyfile(BASE / "project.py", script)
            catalog, judgments, output = (root / name for name in
                                         ("catalog.json", "judgments.json", "report.json"))
            # Include ignored fields and object keys: search returns the original
            # document, not just the validated/indexed retrieval fields.
            for value in ("\ud800", "\udfff", "中文 \U0001f680"):
                documents = [{"id": "a", "description": "alpha " + value,
                              "metadata": {value: [value]}}]
                labels = {"status": value, "queries": [
                    {"id": split + value, "split": split, "text": "alpha", "labels": [
                        {"id": "a", "grade": 2, "quote": "alpha", "reason": "Synthetic Unicode fixture."}]}
                    for split in ("development", "held_out")]}
                catalog.write_text(json.dumps(documents), encoding="utf-8")
                judgments.write_text(json.dumps(labels), encoding="utf-8")
                for mode in ("search", "evaluate", "evaluate-output"):
                    with self.subTest(value=ascii(value), mode=mode):
                        output.write_bytes(b"existing report")
                        originals = {p: p.read_bytes() for p in (catalog, judgments)}
                        args = ["search", "alpha"] if mode == "search" else [
                            "evaluate", "--judgments", str(judgments)]
                        args += ["--catalog", str(catalog)]
                        if mode == "evaluate-output":
                            args += ["--output", str(output)]
                        process = run_cli(
                            [sys.executable, "-I", "-B", str(script), *args], cwd=root,
                            capture_output=True, timeout=10)
                        self.assertEqual(process.returncode, 0, process.stderr)
                        self.assertEqual(process.stderr, b"")
                        result = json.loads(process.stdout.decode("ascii"))
                        if mode == "search":
                            self.assertEqual(result[0]["document"], documents[0])
                        else:
                            self.assertEqual(result["judgment_status"], value)
                            self.assertEqual({row["query_id"] for row in result["per_query"]},
                                             {query["id"] for query in labels["queries"]})
                            self.assertTrue(all(row["ndcg_at_10"] == 1 and row["mrr"] == 1
                                                for row in result["per_query"]))
                        if mode == "evaluate-output":
                            self.assertEqual(json.loads(output.read_text(encoding="ascii")), result)
                        else:
                            self.assertEqual(output.read_bytes(), b"existing report")
                        for path, content in originals.items():
                            self.assertEqual(path.read_bytes(), content)

    def test_report_io_failures_preserve_previous_output(self):
        # Inject failures at actual write/close/replace boundaries of both CLIs.
        # run_cli executes an isolated copy's __main__, not a mocked evaluator.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("project.py", "sensitivity.py", "example_catalog.json", "example_judgments.json"):
                shutil.copyfile(BASE / name, root / name)
            originals = {p: p.read_bytes() for p in root.iterdir()}
            real_open, real_replace = io.open, Path.replace
            output = root / "nested" / "report.json"
            output.parent.mkdir()

            class FailingStream:
                def __init__(self, stream, stage):
                    self.stream, self.stage = stream, stage

                def __getattr__(self, name):
                    return getattr(self.stream, name)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    result = self.stream.__exit__(*args)
                    if self.stage == "close":
                        raise OSError("synthetic close failure")
                    return result

                def write(self, text):
                    if self.stage == "write":
                        self.stream.write(text[:17])
                        self.stream.flush()
                        raise OSError("synthetic write failure")
                    return self.stream.write(text)

                def close(self):
                    was_closed = self.stream.closed
                    self.stream.close()
                    if self.stage == "close" and not was_closed:
                        raise OSError("synthetic close failure")

            for script in ("project.py", "sensitivity.py"):
                command = [sys.executable, "-I", "-B", str(root / script)]
                if script == "project.py":
                    command += ["evaluate"]
                command += ["--catalog", str(root / "example_catalog.json"), "--judgments",
                            str(root / "example_judgments.json"), "--output", str(output)]
                for existing in (False, True):
                    for stage in ("write", "close", "replace", "success"):
                        with self.subTest(script=script, existing=existing, stage=stage):
                            output.unlink(missing_ok=True)
                            old = b"previous complete report\n"
                            if existing:
                                output.write_bytes(old)

                            def open_stream(file, mode="r", *args, **kwargs):
                                stream = real_open(file, mode, *args, **kwargs)
                                if "w" in mode and stage in ("write", "close"):
                                    return FailingStream(stream, stage)
                                return stream

                            def replace(source, destination):
                                if stage == "replace":
                                    raise OSError("synthetic replace failure")
                                return real_replace(source, destination)

                            with patch("io.open", open_stream), patch.object(Path, "replace", replace):
                                process = run_cli(command, cwd=root, capture_output=True, text=True)
                            if stage == "success":
                                self.assertEqual(process.returncode, 0, process.stderr)
                                self.assertEqual(json.loads(output.read_text(encoding="utf-8")),
                                                 json.loads(process.stdout))
                                self.assertEqual(json.loads(process.stdout)["documents"], 4)
                            else:
                                self.assertEqual(process.returncode, 2, process.stderr)
                                self.assertEqual(process.stdout, "")
                                self.assertIn("synthetic " + stage + " failure", process.stderr)
                                self.assertNotIn("Traceback", process.stderr)
                                self.assertEqual(output.exists(), existing)
                                if existing:
                                    self.assertEqual(output.read_bytes(), old)
                            self.assertEqual(list(output.parent.iterdir()), [output] if output.exists() else [])
                            self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_evaluate_output_cannot_overwrite_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "project.py"
            shutil.copyfile(BASE / "project.py", script)
            catalog, judgments, hashes, sidecar = (root / name for name in
                ("catalog.json", "judgments.json", "hashes.json", "provenance.txt"))
            catalog.write_text(json.dumps(self.documents), encoding="utf-8")
            judgments.write_text(json.dumps(self.judgments), encoding="utf-8")
            sidecar.write_text("Synthetic provenance, not real source evidence.", encoding="utf-8")
            hashes.write_text(json.dumps({path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                          for path in (catalog, sidecar)}), encoding="utf-8")
            originals = {path: path.read_bytes() for path in (catalog, judgments, hashes, sidecar)}
            alias = root / "catalog-alias.json"
            alias.hardlink_to(catalog)
            (root / "nested").mkdir()
            for output in (catalog, judgments, hashes, sidecar, alias,
                           root / "nested" / ".." / "catalog.json"):
                process = run_cli(
                    [sys.executable, "-I", "-B", str(script), "evaluate", "--catalog", str(catalog),
                     "--judgments", str(judgments), "--hashes", str(hashes), "--output", str(output)],
                    cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=10)
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertIn("output must not overwrite an input file", process.stderr)
                self.assertEqual(process.stdout, "")
                for path, content in originals.items():
                    self.assertEqual(path.read_bytes(), content)
            # A distinct output remains usable, including existing output files.
            output = root / "result.json"
            output.write_text("old report", encoding="utf-8")
            process = run_cli(
                [sys.executable, "-I", "-B", str(script), "evaluate", "--catalog", str(catalog),
                 "--judgments", str(judgments), "--hashes", str(hashes), "--output", str(output)],
                cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report, json.loads(process.stdout))
            self.assertEqual(report["aggregates"]["held_out"]["bm25"]["mrr"], 1)

    def test_isolated_release_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("project.py", "example_catalog.json", "example_judgments.json"):
                shutil.copyfile(BASE / name, root / name)
            def run(*arguments):
                return subprocess.run([sys.executable, "-I", "-S", "-B", str(root / "project.py"), *arguments],
                                      cwd=root, text=True, encoding="utf-8", capture_output=True, timeout=10)
            for query, expected in (("browser automation CLI", "s1"), ("persistent SQLite", "s2")):
                process = run("search", query)
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(json.loads(process.stdout)[0]["id"], expected)
            process = run("search", "")
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout), [])
            process = run("search", "browser", "--limit", "-1")
            self.assertEqual(process.returncode, 2)
            process = run("search", "browser", "--catalog", "missing.json")
            self.assertEqual(process.returncode, 2)
            process = run("evaluate", "--output", "results.json")
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads((root / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["aggregates"]["held_out"]["bm25"]["mrr"], 1)
            assert_retrieval_diagnostics(self, result, self.documents, self.judgments)

    def test_supplied_catalog_duplicate_descriptions_and_no_relevant_hits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(BASE / "project.py", root / "project.py")
            documents = [{"id": "b", "description": "identical browser automation"},
                         {"id": "a", "description": "identical browser automation"}]
            catalog = root / "catalog.json"
            judgments = root / "judgments.json"
            judgments.write_text(json.dumps({"status": "synthetic edge cases", "queries": [
                {"id": "dev", "split": "development", "text": "browser automation",
                 "labels": [{"id": "a", "grade": 2, "quote": "identical browser automation",
                             "reason": "Synthetic matching document."}]},
                {"id": "held", "split": "held_out", "text": "unmatchedtoken",
                 "labels": [{"id": "a", "grade": 2, "quote": "identical browser automation",
                             "reason": "Synthetic relevant item with no query-token overlap."}]}
            ]}), encoding="utf-8")

            def run(*arguments):
                process = run_cli(
                    [sys.executable, "-I", str(root / "project.py"), *arguments],
                    cwd=root, text=True, encoding="utf-8", capture_output=True, timeout=10)
                self.assertEqual(process.returncode, 0, process.stderr)
                return json.loads(process.stdout)

            for ordering in (documents, list(reversed(documents))):
                catalog.write_text(json.dumps(ordering), encoding="utf-8")
                for algorithm in project.ALGORITHMS:
                    hits = run("search", "browser automation", "--catalog", str(catalog),
                               "--algorithm", algorithm)
                    self.assertEqual([hit["id"] for hit in hits], ["a", "b"])
                    self.assertEqual(hits[0]["score"], hits[1]["score"])
                    self.assertEqual(run("search", "unmatchedtoken", "--catalog", str(catalog),
                                         "--algorithm", algorithm), [])
            report = run("evaluate", "--catalog", str(catalog), "--judgments", str(judgments))
            for algorithm in project.ALGORITHMS:
                measured = report["aggregates"]["held_out"][algorithm]
                self.assertEqual(measured["ndcg_at_10"], 0)
                self.assertEqual(measured["mrr"], 0)
                row = next(row for row in report["per_query"]
                           if row["split"] == "held_out" and row["algorithm"] == algorithm)
                self.assertEqual(row["top10"], [])
                self.assertEqual(row["judged_at_10"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
