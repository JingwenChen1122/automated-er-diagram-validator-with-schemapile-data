"""
Score the constraint-solver predictions against ground truth and group
every mistake by cause.  The numbers in this method's README come from
this script.

Run from the repository root:

    python -m src.methods.constraint_solver.analyze_predictions

Reads   data/{train,dev,test}.jsonl
        outputs/constraint_solver/predictions_train.jsonl
        outputs/constraint_solver/predictions_dev.jsonl
        outputs/constraint_solver/predictions.jsonl        (test)

This is a method-local analysis script, not the shared evaluation code
in src/evaluation/.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "constraint_solver"
SPLITS = {
    "train": OUTPUT_DIR / "predictions_train.jsonl",
    "dev": OUTPUT_DIR / "predictions_dev.jsonl",
    "test": OUTPUT_DIR / "predictions.jsonl",
}
E04 = "CARDINALITY_UNIQUENESS_CONFLICT"
ONE = {"0..1", "1"}


def load(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["case_id"]: row for row in rows}


def location(error: dict) -> tuple:
    return (
        error["error_type"],
        error.get("entity"),
        error.get("attribute"),
        error.get("relationship"),
    )


def cause_of_type_error(case: dict, prediction: dict) -> str:
    """One label per case whose predicted error-type set is wrong."""
    truth = case["ground_truth"]["errors"]
    truth_types = {e["error_type"] for e in truth}
    predicted_types = {e["error_type"] for e in prediction["errors"]}
    relationships = {r["name"]: r for r in case["relationships"]}
    pair_count = collections.Counter(
        frozenset((r["parent"], r["child"]))
        for r in case["relationships"]
    )
    truth_relationships = {e.get("relationship") for e in truth}
    labels = set()

    for missed in truth_types - predicted_types:
        labels.add(
            "missed E04: foreign key is the sole primary key"
            if missed == E04
            else f"missed {missed}"
        )

    for error in prediction["errors"]:
        if error["error_type"] in truth_types:
            continue

        rel = relationships.get(error.get("relationship"))
        mutual = bool(rel) and pair_count[
            frozenset((rel["parent"], rel["child"]))
        ] > 1

        if error["error_type"] != E04:
            labels.add(f"extra {error['error_type']}")
        elif (
            rel
            and rel["child_cardinality"] in ONE
            and error.get("relationship") in truth_relationships
        ):
            labels.add("extra E04: cascade on incomplete composite FK")
        elif rel and mutual and rel["child_cardinality"] not in ONE:
            labels.add("extra E04: reverse-direction requirement bug")
        else:
            labels.add("extra E04: other")

    return " + ".join(sorted(labels))


def cause_of_location_error(case: dict, prediction: dict) -> str:
    truth = sorted(location(e) for e in case["ground_truth"]["errors"])
    predicted = sorted(location(e) for e in prediction["errors"])

    if len(truth) != len(predicted):
        return f"{truth[0][0]}: different number of errors"

    fields = ["type", "entity", "attribute", "relationship"]
    differing = sorted(
        {
            fields[i]
            for a, b in zip(truth, predicted)
            for i in range(4)
            if a[i] != b[i]
        }
    )
    return f"{truth[0][0]}: {', '.join(differing)} differs"


def main() -> None:
    total = collections.Counter()
    per_type = collections.defaultdict(collections.Counter)
    type_causes = collections.Counter()
    location_causes = collections.Counter()

    print("== Per split ==")

    for split, prediction_path in SPLITS.items():
        cases = load(ROOT / "data" / f"{split}.jsonl")
        predictions = load(prediction_path)
        counts = collections.Counter()
        runtimes = []

        for case_id, prediction in predictions.items():
            case = cases[case_id]
            truth = case["ground_truth"]
            truth_types = {e["error_type"] for e in truth["errors"]}
            predicted_types = {
                e["error_type"] for e in prediction["errors"]
            }
            type_ok = truth_types == predicted_types
            location_ok = {
                location(e) for e in truth["errors"]
            } == {location(e) for e in prediction["errors"]}

            counts["cases"] += 1
            counts["validity_correct"] += (
                prediction["predicted_valid"] == truth["valid"]
            )
            counts["type_set_correct"] += type_ok
            counts["type_and_location_correct"] += location_ok
            runtimes.append(prediction["runtime_ms"])

            if truth["valid"]:
                counts["false_positive_on_valid"] += (
                    not prediction["predicted_valid"]
                )
            else:
                counts["false_negative_on_invalid"] += prediction[
                    "predicted_valid"
                ]

            for name in truth_types | predicted_types:
                in_truth = name in truth_types
                in_pred = name in predicted_types
                per_type[name]["tp"] += in_truth and in_pred
                per_type[name]["fp"] += in_pred and not in_truth
                per_type[name]["fn"] += in_truth and not in_pred

            if not type_ok:
                type_causes[cause_of_type_error(case, prediction)] += 1
            elif not location_ok:
                location_causes[
                    cause_of_location_error(case, prediction)
                ] += 1

        n = counts["cases"]
        print(
            f"{split:5s} cases={n:4d} "
            f"validity={counts['validity_correct']:4d} "
            f"({counts['validity_correct'] / n:.1%}) "
            f"type_set={counts['type_set_correct']:4d} "
            f"({counts['type_set_correct'] / n:.1%}) "
            f"type+location={counts['type_and_location_correct']:4d} "
            f"({counts['type_and_location_correct'] / n:.1%}) "
            f"FP_on_valid={counts['false_positive_on_valid']} "
            f"FN_on_invalid={counts['false_negative_on_invalid']} "
            f"mean_ms={sum(runtimes) / n:.1f} max_ms={max(runtimes):.1f}"
        )
        total += counts

    n = total["cases"]
    print(
        f"ALL   cases={n:4d} "
        f"validity={total['validity_correct']:4d} "
        f"({total['validity_correct'] / n:.1%}) "
        f"type_set={total['type_set_correct']:4d} "
        f"({total['type_set_correct'] / n:.1%}) "
        f"type+location={total['type_and_location_correct']:4d} "
        f"({total['type_and_location_correct'] / n:.1%}) "
        f"FP_on_valid={total['false_positive_on_valid']} "
        f"FN_on_invalid={total['false_negative_on_invalid']}"
    )

    print("\n== Per error type (all splits, case level) ==")

    for name in sorted(per_type):
        k = per_type[name]
        precision = k["tp"] / max(k["tp"] + k["fp"], 1)
        recall = k["tp"] / max(k["tp"] + k["fn"], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        print(
            f"{name:38s} tp={k['tp']:3d} fp={k['fp']:3d} "
            f"fn={k['fn']:3d} P={precision:.3f} R={recall:.3f} "
            f"F1={f1:.3f}"
        )

    print(
        f"\n== Wrong error-type set: {sum(type_causes.values())} "
        "cases, by cause =="
    )

    for cause, count in type_causes.most_common():
        print(f"{count:4d}  {cause}")

    print(
        "\n== Right types, wrong location: "
        f"{sum(location_causes.values())} cases, by cause =="
    )

    for cause, count in location_causes.most_common():
        print(f"{count:4d}  {cause}")


if __name__ == "__main__":
    main()
