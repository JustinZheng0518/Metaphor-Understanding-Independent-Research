"""Compare same-form random pairing against context-matched pairing."""

import argparse
import csv
import hashlib
import json
import random
import unicodedata

import numpy as np
import pandas as pd
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train_roberta_fusion_pair_ranking import train_one_epoch
from train_roberta_pair_ranking import (
    BATCH_SIZE,
    CKPT_DIR,
    DEV_PATH,
    EPOCHS,
    LR,
    MAX_LENGTH,
    MODEL_NAME,
    PATIENCE,
    RANK_WEIGHT,
    RESULTS_DIR,
    TRAIN_PATH,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    RoBERTaMetaphorClassifier,
    VUADataset,
    evaluate,
    make_collator,
)

PAIR_DIR = RESULTS_DIR / "vua_context_pairs_seed42"
PAIR_FILES = {
    "same_form_random": PAIR_DIR / "same_form_random.csv",
    "context_matched": PAIR_DIR / "context_matched.csv",
}


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def load_pairs(path, train):
    labels = train.df["label"].tolist()
    lemmas = [normalize(value) for value in train.df["lemma"]]
    forms = [normalize(value) for value in train.df["verb"]]
    pairs = []
    used = set()

    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, strict=True):
            literal_id = row["literal_row_id"]
            metaphor_id = row["metaphor_row_id"]
            left = train.id_to_index.get(literal_id)
            right = train.id_to_index.get(metaphor_id)
            if left is None or right is None:
                raise ValueError(f"{path.name}: pair references a row outside train.csv")

            group = normalize(row["lemma"]), normalize(row["word_form"])
            if (
                labels[left] != 0
                or labels[right] != 1
                or (lemmas[left], forms[left]) != group
                or (lemmas[right], forms[right]) != group
                or left in used
                or right in used
            ):
                raise ValueError(f"{path.name}: invalid pair {literal_id}, {metaphor_id}")

            used.update((left, right))
            pairs.append((left, right))

    if len(pairs) != 1973:
        raise ValueError(f"{path.name}: expected 1973 pairs, found {len(pairs)}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=tuple(PAIR_FILES))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name = f"roberta_vua_context_rank_{args.mode}_seed{args.seed}"
    config_path = RESULTS_DIR / f"{name}_config.json"
    history_path = RESULTS_DIR / f"{name}_history.csv"
    predictions_path = RESULTS_DIR / f"{name}_dev_predictions.csv"
    checkpoint_path = CKPT_DIR / f"{name}_best.pt"

    for path in (config_path, history_path, predictions_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=True, add_prefix_space=True
    )
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected the fast RoBERTa tokenizer.")

    train = VUADataset(TRAIN_PATH, tokenizer)
    dev = VUADataset(DEV_PATH, tokenizer)
    manifests = {mode: load_pairs(path, train) for mode, path in PAIR_FILES.items()}
    random_pairs = manifests["same_form_random"]
    matched_pairs = manifests["context_matched"]

    if (
        [left for left, _ in random_pairs] != [left for left, _ in matched_pairs]
        or sorted(right for _, right in random_pairs)
        != sorted(right for _, right in matched_pairs)
    ):
        raise ValueError("The two manifests must use exactly the same endpoints.")

    pairs = manifests[args.mode]
    collate = make_collator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=list,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=0
    )

    model = RoBERTaMetaphorClassifier().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    def lr_factor(step):
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "model": MODEL_NAME,
        "pooling": "last_layer_target_subword_mean",
        "mode": args.mode,
        "seed": args.seed,
        "rank_weight": RANK_WEIGHT,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "train_rows": len(train),
        "dev_rows": len(dev),
        "pairs_per_epoch": len(pairs),
        "pair_file": str(PAIR_FILES[args.mode]),
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (TRAIN_PATH, DEV_PATH, *PAIR_FILES.values())
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(f"Mode: {args.mode} | Device: {device} | Seed: {args.seed}", flush=True)
    print(f"Train: {len(train)} | Dev: {len(dev)} | Pairs: {len(pairs)}")
    print(f"Rank weight: {RANK_WEIGHT} | Pair file: {PAIR_FILES[args.mode].name}")

    history = []
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    for epoch in range(1, EPOCHS + 1):
        ce_loss, rank_loss = train_one_epoch(
            model, train, train_loader, pairs, collate,
            optimizer, scheduler, device, args.seed, epoch,
        )
        metrics, predictions = evaluate(model, dev_loader, dev, device)
        history.append({
            "epoch": epoch,
            "train_ce_loss": ce_loss,
            "train_rank_loss": rank_loss,
            **{f"dev_{key}": value for key, value in metrics.items()},
        })
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8")

        print(
            f"Epoch {epoch} | Dev P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | F1={metrics['f1']:.4f}",
            flush=True,
        )

        if metrics["f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = metrics["f1"], epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": MODEL_NAME,
                "mode": args.mode,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "best_dev_f1": best_f1,
                "rank_weight": RANK_WEIGHT,
            }, checkpoint_path)
            predictions.to_csv(predictions_path, index=False, encoding="utf-8")
            print("Saved best checkpoint!", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.", flush=True)
                break

    print(f"\nBest Dev F1: {best_f1:.4f} | Best epoch: {best_epoch}")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Dev predictions:", predictions_path)
    print("Config:", config_path)


if __name__ == "__main__":
    main()