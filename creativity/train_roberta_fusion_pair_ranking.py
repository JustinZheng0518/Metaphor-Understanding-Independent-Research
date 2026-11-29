"""Train RoBERTa with last-four-layer fusion and same-lemma pair ranking."""

import argparse
import csv
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
import transformers
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train_roberta_layer_fusion_high_lr import (
    FUSION_LAYERS,
    FUSION_LR,
    RoBERTaLayerFusion,
)
from train_roberta_pair_ranking import (
    BATCH_SIZE,
    CKPT_DIR,
    DEV_PATH,
    EPOCHS,
    LR,
    MAX_LENGTH,
    MODEL_NAME,
    PAIR_PATH,
    PATIENCE,
    RANK_WEIGHT,
    RESULTS_DIR,
    TRAIN_PATH,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    VUADataset,
    build_pairs,
    evaluate,
    forward_batch,
    make_collator,
)


def train_one_epoch(
    model, train, loader, pairs, collate, optimizer, scheduler, device, seed, epoch
):
    model.train()
    pair_order = list(range(len(pairs)))
    random.Random(seed + epoch).shuffle(pair_order)

    steps = len(loader)
    ce_sum, rank_sum = 0.0, 0.0
    rows_seen, pairs_seen = 0, 0

    for step, classification_items in enumerate(loader, start=1):
        start = (step - 1) * len(pairs) // steps
        end = step * len(pairs) // steps

        pair_indices = [
            index
            for pair_id in pair_order[start:end]
            for index in pairs[pair_id]
        ]
        items = classification_items + [train[index] for index in pair_indices]
        n_classification = len(classification_items)
        n_pairs = end - start

        optimizer.zero_grad(set_to_none=True)
        logits, labels, _ = forward_batch(model, collate(items), device)

        ce_loss = F.cross_entropy(
            logits[:n_classification], labels[:n_classification]
        )

        rank_loss = ce_loss.new_zeros(())
        if n_pairs:
            pair_logits = logits[n_classification:]
            scores = pair_logits[:, 1] - pair_logits[:, 0]
            literal_scores, metaphor_scores = scores.reshape(-1, 2).unbind(dim=1)
            rank_loss = F.softplus(literal_scores - metaphor_scores).mean()

        loss = ce_loss + RANK_WEIGHT * rank_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        rows_seen += n_classification
        pairs_seen += n_pairs
        ce_sum += ce_loss.item() * n_classification
        rank_sum += rank_loss.item() * n_pairs

        if step % 100 == 0 or step == steps:
            print(
                f"Epoch {epoch}/{EPOCHS} | Step {step}/{steps} | "
                f"CE={ce_sum / rows_seen:.4f} | "
                f"Rank={rank_sum / max(1, pairs_seen):.4f}",
                flush=True,
            )

    if rows_seen != len(train) or pairs_seen != len(pairs):
        raise RuntimeError("Epoch did not cover all classification rows and pairs.")

    return ce_sum / rows_seen, rank_sum / pairs_seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name = f"roberta_vua_lemma_fusion_rank_same_lemma_seed{args.seed}"
    config_path = RESULTS_DIR / f"{name}_config.json"
    pairs_path = RESULTS_DIR / f"{name}_pairs.csv"
    history_path = RESULTS_DIR / f"{name}_history.csv"
    predictions_path = RESULTS_DIR / f"{name}_dev_predictions.csv"
    checkpoint_path = CKPT_DIR / f"{name}_best.pt"

    for path in (config_path, pairs_path, history_path, predictions_path, checkpoint_path):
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
        raise ValueError("Expected a fast RoBERTa tokenizer with two special tokens.")

    train = VUADataset(TRAIN_PATH, tokenizer)
    dev = VUADataset(DEV_PATH, tokenizer)
    pairs = build_pairs(train, "same_lemma", args.seed)

    print("\n===== A+B RUN CONFIG =====", flush=True)
    print(f"Model: {MODEL_NAME} | Device: {device} | Seed: {args.seed}")
    print(f"Train: {len(train)} | Dev: {len(dev)} | Same-lemma pairs: {len(pairs)}")
    print(f"Fusion layers: {FUSION_LAYERS} | Rank weight: {RANK_WEIGHT}")
    print(f"Backbone/classifier LR: {LR} | Fusion LR: {FUSION_LR}")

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
        dev,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    model = RoBERTaLayerFusion().to(device)
    base_params = [
        param for param in model.parameters() if param is not model.layer_logits
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": LR},
            {"params": [model.layer_logits], "lr": FUSION_LR},
        ],
        weight_decay=WEIGHT_DECAY,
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
        "experiment": "vua_layer_fusion_same_lemma_ranking",
        "model": MODEL_NAME,
        "seed": args.seed,
        "fusion_layers": list(FUSION_LAYERS),
        "learning_rate": LR,
        "fusion_learning_rate": FUSION_LR,
        "rank_weight": RANK_WEIGHT,
        "pairs_per_epoch": len(pairs),
        "train_rows": len(train),
        "dev_rows": len(dev),
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (TRAIN_PATH, DEV_PATH, PAIR_PATH)
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    row_ids = train.df["row_id"].tolist()
    lemmas = train.df["lemma"].tolist()
    with pairs_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["literal_row_id", "metaphor_row_id", "lemma"])
        writer.writerows((row_ids[i], row_ids[j], lemmas[i]) for i, j in pairs)

    history = []
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    print("\n===== FULL TRAINING =====", flush=True)

    for epoch in range(1, EPOCHS + 1):
        ce_loss, rank_loss = train_one_epoch(
            model, train, train_loader, pairs, collate,
            optimizer, scheduler, device, args.seed, epoch,
        )

        metrics, predictions = evaluate(model, dev_loader, dev, device)
        weights = torch.softmax(model.layer_logits.detach(), dim=0).cpu().tolist()

        history.append({
            "epoch": epoch,
            "train_ce_loss": ce_loss,
            "train_rank_loss": rank_loss,
            **{f"dev_{key}": value for key, value in metrics.items()},
            **{
                f"weight_layer_{layer}": weight
                for layer, weight in zip(FUSION_LAYERS, weights)
            },
        })
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8")

        print(
            f"\nEpoch {epoch} | Dev Loss={metrics['loss']:.4f} | "
            f"P={metrics['precision']:.4f} | R={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f}",
            flush=True,
        )
        print("Layer weights:", [round(weight, 4) for weight in weights])

        if metrics["f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = metrics["f1"], epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": MODEL_NAME,
                "best_epoch": best_epoch,
                "best_dev_f1": best_f1,
                "seed": args.seed,
                "mode": "fusion_same_lemma",
                "rank_weight": RANK_WEIGHT,
                "fusion_learning_rate": FUSION_LR,
                "fusion_layers": list(FUSION_LAYERS),
                "layer_weights": weights,
            }, checkpoint_path)
            predictions.to_csv(predictions_path, index=False, encoding="utf-8")
            print("Saved best checkpoint!", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.", flush=True)
                break

    print("\n===== TRAINING COMPLETE =====")
    print(f"Best Dev F1: {best_f1:.4f} | Best epoch: {best_epoch}")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Dev predictions:", predictions_path)
    print("Pairs:", pairs_path)
    print("Config:", config_path)
    print("Test set: NOT EVALUATED")


if __name__ == "__main__":
    main()