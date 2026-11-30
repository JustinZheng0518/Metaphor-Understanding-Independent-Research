import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train_roberta_pair_ranking import (
    BATCH_SIZE,
    CKPT_DIR,
    DATA_DIR,
    MODEL_NAME,
    RESULTS_DIR,
    RoBERTaMetaphorClassifier,
    VUADataset,
    evaluate,
    make_collator,
)


def select_threshold(dev_path):
    dev = pd.read_csv(dev_path)
    precision, recall, thresholds = precision_recall_curve(
        dev["label"], dev["p_metaphor"]
    )
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    scores = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    tied = thresholds[np.isclose(scores, scores.max(), rtol=0, atol=1e-12)]
    return float(tied[np.argmin(np.abs(tied - 0.5))])


def within_lemma_rank(predictions):
    scores = [
        roc_auc_score(group["label"], group["p_metaphor"])
        for _, group in predictions.groupby("lemma")
        if group["label"].nunique() == 2
    ]
    return float(np.mean(scores))


def main():
    base = "roberta_vua_lemma_last_layer"
    run_names = {42: base, 43: f"{base}_seed43", 44: f"{base}_seed44"}
    output = RESULTS_DIR / "vua_plain_roberta_multiseed_test"
    output.mkdir(parents=True, exist_ok=True)

    thresholds = {
        seed: select_threshold(RESULTS_DIR / f"{name}_dev_predictions.csv")
        for seed, name in run_names.items()
    }
    pd.Series(thresholds, name="dev_threshold").rename_axis("seed").to_csv(
        output / "dev_thresholds.csv"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=True, add_prefix_space=True
    )
    dataset = VUADataset(DATA_DIR / "test.csv", tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collator(tokenizer.pad_token_id),
    )
    print(f"Official Test rows: {len(dataset)}", flush=True)

    model = RoBERTaMetaphorClassifier().to(device)
    rows = []
    for seed, name in run_names.items():
        checkpoint = torch.load(
            CKPT_DIR / f"{name}_best.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        metrics, predictions = evaluate(model, loader, dataset, device)
        labels = predictions["label"]
        scores = predictions["p_metaphor"]
        tuned = (scores >= thresholds[seed]).astype(int)
        rows.append({
            "seed": seed,
            "default_f1": metrics["f1"],
            "tuned_f1": f1_score(labels, tuned, zero_division=0),
            "ap": average_precision_score(labels, scores),
            "rank": within_lemma_rank(predictions),
        })
        predictions.assign(tuned_prediction=tuned).to_csv(
            output / f"seed{seed}_test_predictions.csv", index=False
        )
        print(f"Finished seed {seed}", flush=True)

    results = pd.DataFrame(rows).set_index("seed")
    results.to_csv(output / "test_metrics.csv")
    print("\nOfficial Test scores (0--100)")
    print((100 * results).round(2).to_string())
    print("\nMean and sample standard deviation (0--100)")
    print((100 * results.agg(["mean", "std"])).round(2).to_string())


if __name__ == "__main__":
    main()