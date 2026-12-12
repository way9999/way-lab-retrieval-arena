"""Leave-one-judgment-out sensitivity; never creates or changes relevance labels."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path


if __package__:
    from . import project
else:
    spec = importlib.util.spec_from_file_location("arena_project", Path(__file__).with_name("project.py"))
    project = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(project)


def score(order, grades):
    """Independent metric loop, including ideal labels absent from the ranking."""
    ideal = sum((2 ** grade - 1) / math.log2(position + 2)
                for position, grade in enumerate(sorted(grades.values(), reverse=True)[:10]))
    dcg = sum((2 ** grades.get(identity, 0) - 1) / math.log2(position + 2)
              for position, identity in enumerate(order[:10]))
    reciprocal = next((1 / position for position, identity in enumerate(order, 1)
                       if grades.get(identity, 0) > 0), 0.0)
    return {"ndcg_at_10": dcg / ideal if ideal else 0.0, "mrr": reciprocal}


def aggregate(queries, rows):
    return {split: {algorithm: {
        metric: sum(rows[(query["id"], algorithm)][metric] for query in group) / len(group)
        for metric in ("ndcg_at_10", "mrr")}
        for algorithm in project.ALGORITHMS} if group else None
        for split in ("development", "held_out")
        for group in ([query for query in queries if query["split"] == split],)}


def choose(aggregates):
    return min(project.ALGORITHMS, key=lambda algorithm: (
        -aggregates["development"][algorithm]["ndcg_at_10"],
        -aggregates["development"][algorithm]["mrr"], algorithm))


def query_omissions(queries, rows, baseline_winner):
    """Omit whole queries without reranking or borrowing held-out selection data."""
    trials = []
    for removed in queries:
        remaining = [query for query in queries if query is not removed]
        values = aggregate(remaining, rows)
        winner = choose(values) if values["development"] is not None else None
        trials.append({"query_id": removed["id"], "split": removed["split"],
                       "remaining_queries": {split: sum(query["split"] == split for query in remaining)
                                             for split in ("development", "held_out")},
                       "aggregates": values, "development_winner": winner,
                       "winner_changed": winner != baseline_winner if winner is not None else None})
    summaries = {}
    for split in ("development", "held_out"):
        group = [trial for trial in trials if trial["split"] == split]
        summaries[split] = {
            "trials": len(group),
            "unselectable_trials": sum(trial["development_winner"] is None for trial in group),
            "winner_counts": {algorithm: sum(trial["development_winner"] == algorithm for trial in group)
                              for algorithm in project.ALGORITHMS},
            "winner_changes": sum(trial["winner_changed"] is True for trial in group)}
    return {"scope": "One whole query omitted per trial; fixed rankings and labels. "
                     "Empty splits have null aggregates; no development queries means no winner. "
                     "Held-out queries never select the winner. Not confidence intervals or relevance truth.",
            "by_removed_split": summaries, "trials": trials}


def analyze(documents, judgments):
    """Freeze full rankings, then omit each existing query/document label once.

    A removed label becomes unjudged, not a new grade-0 assertion. Trials with
    no positive labels are retained with zero nDCG/MRR and explicitly flagged.
    """
    index = documents if isinstance(documents, project.Index) else project.Index(documents)
    project.validate_judgments(index, judgments)
    queries = judgments["queries"]
    orders, baseline_rows = {}, {}
    for query in queries:
        grades = {str(label["id"]): label["grade"] for label in query["labels"]}
        for algorithm in project.ALGORITHMS:
            key = (query["id"], algorithm)
            orders[key] = [hit["id"] for hit in index.rank(query["text"], index.size, algorithm)]
            baseline_rows[key] = score(orders[key], grades)
    baseline = aggregate(queries, baseline_rows)
    baseline_winner = choose(baseline)
    trials = []
    for query in queries:
        grades = {str(label["id"]): label["grade"] for label in query["labels"]}
        for label in query["labels"]:
            removed = str(label["id"])
            remaining = {identity: grade for identity, grade in grades.items() if identity != removed}
            rows = baseline_rows.copy()
            for algorithm in project.ALGORITHMS:
                key = (query["id"], algorithm)
                rows[key] = score(orders[key], remaining)
            values = aggregate(queries, rows)
            winner = choose(values)
            trials.append({"query_id": query["id"], "split": query["split"],
                           "removed_document_id": removed, "removed_grade": label["grade"],
                           "remaining_positive_labels": sum(grade > 0 for grade in remaining.values()),
                           "development_winner": winner,
                           "winner_changed": winner != baseline_winner, "aggregates": values})
    summaries = {}
    for split in ("development", "held_out"):
        group = [trial for trial in trials if trial["split"] == split]
        summaries[split] = {
            "trials": len(group),
            "winner_counts": {algorithm: sum(trial["development_winner"] == algorithm for trial in group)
                              for algorithm in project.ALGORITHMS},
            "winner_changes": sum(trial["winner_changed"] for trial in group),
            "zero_positive_trials": sum(trial["remaining_positive_labels"] == 0 for trial in group),
            "ranges": {algorithm: {metric: {
                "min": min(trial["aggregates"][split][algorithm][metric] for trial in group),
                "max": max(trial["aggregates"][split][algorithm][metric] for trial in group)}
                for metric in ("ndcg_at_10", "mrr")} for algorithm in project.ALGORITHMS}}
    return {"schema_version": 1, "documents": index.size,
            "scope": "One existing judgment omitted per trial, no new labels or reranking. "
                     "Unjudged remains the incomplete-pool zero convention, not proven irrelevant. "
                     "Development-only selection; held-out omissions never select parameters. "
                     "Deterministic perturbations, not confidence intervals or relevance truth.",
            "baseline": {"development_winner": baseline_winner, "aggregates": baseline},
            "by_removed_split": summaries, "trials": trials,
            "query_omissions": query_omissions(queries, baseline_rows, baseline_winner)}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--hashes", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        verified = project.verify_inputs(args.catalog, args.hashes) if args.hashes else None
        if args.output:
            inputs = [args.catalog, args.judgments]
            if args.hashes:
                inputs += [args.hashes, *(args.catalog.resolve().parent / name for name in verified)]
            project.protect_inputs(args.output, inputs)
        documents = project.load_json(args.catalog)
        if not isinstance(documents, list):
            raise ValueError("catalog must be an array of objects")
        report = analyze(documents, project.load_json(args.judgments))
        report["verified_inputs"] = verified
        text = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
