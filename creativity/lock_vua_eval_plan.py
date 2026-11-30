"""Lock checkpoint identities and development thresholds for VUA evaluation."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
OUTPUT = RESULTS / "vua_official_eval_plan.json"

SEEDS = (42, 43, 44)
IDENTITY_COLUMNS = ["sentence", "verb", "verb_idx", "lemma", "label"]


def relative(path):
    return path.relative_to(ROOT).as_posix()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    return (
        pd.read_csv(path, encoding="utf-8", keep_default_na=False)
        .set_index("row_id", verify_integrity=True)
        .sort_index()
    )


def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )

    # Break ties by choosing the threshold closest to 0.5.
    tied = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    best = min(tied, key=lambda i: (abs(thresholds[i] - 0.5), thresholds[i]))
    return float(thresholds[best]), float(f1[best])


def planned_runs():
    yield "baseline", "plain_roberta", 42, "roberta_vua_lemma_last_layer"

    comparisons = (
        ("lemma", "roberta_vua_lemma_rank", ("random", "same_lemma")),
        ("context", "roberta_vua_context_rank", ("same_form_random", "context_matched")),
    )
    for group, prefix, modes in comparisons:
        for seed in SEEDS:
            for mode in modes:
                yield group, mode, seed, f"{prefix}_{mode}_seed{seed}"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Evaluation plan already exists: {OUTPUT}")

    dev_path = DATA / "dev.csv"
    reference = read_rows(dev_path)[IDENTITY_COLUMNS]
    if len(reference) != 1713 or set(reference["label"]) != {0, 1}:
        raise ValueError("Expected the 1,713-row VUA-Lemma development split.")

    train_hash = sha256(DATA / "train.csv")
    dev_hash = sha256(dev_path)
    entries = []

    for group, mode, seed, name in planned_runs():
        checkpoint = CHECKPOINTS / f"{name}_best.pt"
        prediction_path = RESULTS / f"{name}_dev_predictions.csv"
        history_path = RESULTS / f"{name}_history.csv"
        config_path = RESULTS / f"{name}_config.json"

        config = json.loads(config_path.read_text(encoding="utf-8"))
        hashes = config.get("input_sha256", {})
        if (
            hashes.get("train.csv", config.get("train_sha256")) != train_hash
            or hashes.get("dev.csv", config.get("dev_sha256")) != dev_hash
        ):
            raise ValueError(f"Training data hashes differ for {name}.")

        predictions = read_rows(prediction_path)
        if not predictions[IDENTITY_COLUMNS].equals(reference):
            raise ValueError(f"Development rows do not match for {name}.")

        labels = predictions["label"].to_numpy()
        scores = predictions["p_metaphor"].to_numpy(dtype=float)
        if not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError(f"Invalid metaphor scores for {name}.")
        if not set(predictions["prediction"]).issubset({0, 1}):
            raise ValueError(f"Invalid predicted labels for {name}.")

        default_f1 = float(f1_score(labels, predictions["prediction"]))
        history = pd.read_csv(history_path, encoding="utf-8")
        best_record = history.loc[history["dev_f1"].idxmax()]
        best_epoch = int(best_record["epoch"])
        if not math.isclose(default_f1, float(best_record["dev_f1"]), abs_tol=1e-8):
            raise ValueError(f"Saved Dev predictions disagree with training history for {name}.")

        threshold, tuned_f1 = select_threshold(labels, scores)

        print(
            f"{mode:17s} seed={seed} epoch={best_epoch} "
            f"Dev F1={default_f1:.4f} threshold={threshold:.8f} "
            f"tuned Dev F1={tuned_f1:.4f}",
            flush=True,
        )
        entries.append({
            "comparison": group,
            "mode": mode,
            "seed": seed,
            "checkpoint": relative(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "best_epoch": best_epoch,
            "dev_predictions": relative(prediction_path),
            "dev_default_f1": default_f1,
            "dev_tuned_f1": tuned_f1,
            "threshold": threshold,
        })

    plan = {
        "dataset": "VUA-Lemma",
        "training_sha256": train_hash,
        "dev_sha256": dev_hash,
        "test_file": relative(DATA / "test.csv"),
        "expected_test_rows": 5873,
        "default_decision": "argmax",
        "tuned_decision": "p_metaphor >= threshold",
        "threshold_selection": "Maximum Dev F1. Ties closest to 0.5.",
        "metrics": ["default_f1", "dev_threshold_f1", "ap", "within_lemma_ranking"],
        "runs": entries,
    }

    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")

    print(f"\nLocked {len(entries)} runs in {relative(OUTPUT)}")


if __name__ == "__main__":
    main()