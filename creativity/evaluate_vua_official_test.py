"""Evaluate the locked RoBERTa checkpoints on the official VUA-Verb test set."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from lock_vua_eval_plan import planned_runs, sha256
from train_roberta_pair_ranking import (
    BATCH_SIZE,
    MODEL_NAME,
    RoBERTaMetaphorClassifier,
    VUADataset,
    evaluate,
    make_collator,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma"
PLAN_PATH = RESULTS / "vua_official_eval_plan.json"
OUTPUT = RESULTS / "vua_official_test"


def within_lemma_ranking(predictions):
    scores = []
    comparisons = 0

    for _, group in predictions.groupby("lemma"):
        positives = int(group["label"].sum())
        negatives = len(group) - positives
        if positives and negatives:
            scores.append(
                roc_auc_score(group["label"], group["p_metaphor"])
            )
            comparisons += positives * negatives

    if not scores:
        raise ValueError("No test lemmas contain both literal and metaphorical rows.")

    return sum(scores) / len(scores), len(scores), comparisons


def validate_plan(plan):
    expected = {
        (comparison, mode, seed): f"checkpoints/{name}_best.pt"
        for comparison, mode, seed, name in planned_runs()
    }
    actual = {
        (run["comparison"], run["mode"], run["seed"]): run["checkpoint"]
        for run in plan["runs"]
    }
    if len(plan["runs"]) != len(expected) or actual != expected:
        raise ValueError("The plan does not contain the expected 13 locked runs.")

    if plan["test_file"] != "data/metaphor_cleaned/VUA-Lemma/test.csv":
        raise ValueError("Unexpected test file in the locked plan.")

    for filename, key in (
        ("train.csv", "training_sha256"),
        ("dev.csv", "dev_sha256"),
    ):
        if sha256(DATA / filename) != plan[key]:
            raise ValueError(f"{filename} differs from the locked plan.")

    for run in plan["runs"]:
        if not 0 <= run["threshold"] <= 1:
            raise ValueError(f"Invalid threshold for {run['checkpoint']}")


def load_checkpoint(model, run):
    path = ROOT / run["checkpoint"]

    if sha256(path) != run["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from the locked plan: {path.name}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["model_name"] != MODEL_NAME
        or int(checkpoint["best_epoch"]) != run["best_epoch"]
        or not math.isclose(
            float(checkpoint["best_dev_f1"]),
            run["dev_default_f1"],
            rel_tol=0,
            abs_tol=1e-8,
        )
    ):
        raise ValueError(f"Checkpoint metadata disagrees with the plan: {path.name}")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)


def score_run(model, loader, test, device, run, destination):
    load_checkpoint(model, run)
    default, predictions = evaluate(model, loader, test, device)

    labels = predictions["label"]
    scores = predictions["p_metaphor"]
    threshold = run["threshold"]
    tuned_predictions = (scores >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, tuned_predictions, average="binary", zero_division=0
    )
    rank, eligible_lemmas, comparisons = within_lemma_ranking(predictions)
    ap = average_precision_score(labels, scores)

    predictions["prediction_dev_threshold"] = tuned_predictions
    name = Path(run["checkpoint"]).stem.removesuffix("_best")
    predictions.to_csv(
        destination / f"{name}_test_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    return {
        "comparison": run["comparison"],
        "mode": run["mode"],
        "seed": run["seed"],
        "best_epoch": run["best_epoch"],
        "threshold": threshold,
        "test_rows": len(predictions),
        "default_precision": default["precision"],
        "default_recall": default["recall"],
        "default_f1": default["f1"],
        "dev_threshold_precision": float(precision),
        "dev_threshold_recall": float(recall),
        "dev_threshold_f1": float(f1),
        "ap": float(ap),
        "within_lemma_ranking": rank,
        "eligible_lemmas": eligible_lemmas,
        "within_lemma_comparisons": comparisons,
    }


def paired_differences(metrics):
    by_run = metrics.set_index(["comparison", "mode", "seed"])
    comparisons = (
        ("lemma", "random", "same_lemma"),
        ("context", "same_form_random", "context_matched"),
    )
    measures = ("default_f1", "dev_threshold_f1", "ap", "within_lemma_ranking")

    rows = []
    for group, control, method in comparisons:
        for seed in (42, 43, 44):
            left = by_run.loc[(group, control, seed)]
            right = by_run.loc[(group, method, seed)]
            rows.append({
                "comparison": group,
                "seed": seed,
                "control": control,
                "method": method,
                **{
                    f"{metric}_delta_points": 100 * (right[metric] - left[metric])
                    for metric in measures
                },
            })
    return pd.DataFrame(rows)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Test results already exist: {OUTPUT}")

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    validate_plan(plan)

    test_path = ROOT / plan["test_file"]
    test_hash = sha256(test_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=True, add_prefix_space=True
    )
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected the fast RoBERTa tokenizer.")

    test = VUADataset(test_path, tokenizer)
    if (
        len(test) != plan["expected_test_rows"]
        or len(test) != 5873
        or int(test.df["label"].sum()) != 1761
    ):
        raise ValueError("Unexpected VUA-Verb test row count or label count.")

    loader = DataLoader(
        test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collator(tokenizer.pad_token_id),
        num_workers=0,
    )
    model = RoBERTaMetaphorClassifier().to(device)
    print(f"Official Test: {len(test)} rows | Device: {device}", flush=True)

    with TemporaryDirectory(prefix="vua_test_", dir=RESULTS) as temporary:
        destination = Path(temporary) / "evaluation"
        destination.mkdir()

        rows = []
        for run in plan["runs"]:
            print(f"Evaluating {run['mode']} seed={run['seed']}", flush=True)
            row = score_run(model, loader, test, device, run, destination)
            rows.append(row)
            print(
                f"F1={row['default_f1']:.4f} | "
                f"Dev-threshold F1={row['dev_threshold_f1']:.4f} | "
                f"AP={row['ap']:.4f} | "
                f"Within-lemma={row['within_lemma_ranking']:.4f}",
                flush=True,
            )

        metrics = pd.DataFrame(rows)
        differences = paired_differences(metrics)
        metrics.to_csv(destination / "test_metrics.csv", index=False, encoding="utf-8")
        differences.to_csv(
            destination / "paired_differences.csv", index=False, encoding="utf-8"
        )
        provenance = {
            "eval_plan_sha256": sha256(PLAN_PATH),
            "test_sha256": test_hash,
            "test_rows": len(test),
            "test_metaphors": int(test.df["label"].sum()),
        }
        (destination / "test_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )

        if OUTPUT.exists():
            raise FileExistsError(f"Test results already exist: {OUTPUT}")
        destination.rename(OUTPUT)

    print("\nMean paired test differences (method minus control), in points")
    means = differences.groupby("comparison")[
        [column for column in differences if column.endswith("_delta_points")]
    ].mean()
    print(means.round(2).to_string())
    print(f"\nSaved to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()