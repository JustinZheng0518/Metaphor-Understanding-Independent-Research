"""Train last-layer RoBERTa with matched-endpoint pairwise ranking."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma"
TRAIN_PATH = DATA_DIR / "train.csv"
DEV_PATH = DATA_DIR / "dev.csv"
PAIR_PATH = DATA_DIR / "train_pairs.csv"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"

MODEL_NAME = "roberta-base"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 4
PATIENCE = 2
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
RANK_WEIGHT = 0.1


class VUADataset(Dataset):
    def __init__(self, path, tokenizer):
        self.df = pd.read_csv(
            path,
            encoding="utf-8",
            keep_default_na=False,
            dtype={"row_id": str, "lemma": str},
        ).reset_index(drop=True)

        required = {"sentence", "verb_idx", "label", "lemma", "row_id"}
        if not required.issubset(self.df.columns) or self.df.empty:
            raise ValueError(f"Missing required columns or rows in {path}")
        if not set(self.df["label"]).issubset({0, 1}):
            raise ValueError(f"Invalid binary labels in {path}")
        if self.df["row_id"].eq("").any() or self.df["row_id"].duplicated().any():
            raise ValueError(f"Empty or repeated row_id in {path}")
        if self.df["lemma"].str.strip().eq("").any():
            raise ValueError(f"Empty lemma in {path}")

        self.id_to_index = {
            row_id: index for index, row_id in enumerate(self.df["row_id"])
        }
        self.items = []
        self.centered_count = 0
        available = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)

        for index, row in self.df.iterrows():
            words = row["sentence"].split()
            target_index = int(row["verb_idx"])
            if not 0 <= target_index < len(words):
                raise ValueError(f"Invalid target index in {path}, row {index}")

            encoded = tokenizer(
                words,
                is_split_into_words=True,
                add_special_tokens=False,
                truncation=False,
            )
            ids = encoded["input_ids"]
            word_ids = encoded.word_ids()
            positions = [
                i for i, word_id in enumerate(word_ids) if word_id == target_index
            ]
            if not positions or len(positions) > available:
                raise ValueError(f"Invalid target subwords in {path}, row {index}")

            if len(ids) > available:
                self.centered_count += 1
                first, last = positions[0], positions[-1]
                start = max(
                    0,
                    min(
                        first - (available - len(positions)) // 2,
                        len(ids) - available,
                    ),
                )
                if last >= start + available:
                    start = last - available + 1
                ids = ids[start:start + available]
                word_ids = word_ids[start:start + available]

            input_ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
            target_mask = [0] + [int(i == target_index) for i in word_ids] + [0]

            if len(input_ids) != len(target_mask) or sum(target_mask) != len(positions):
                raise ValueError(f"Target truncated in {path}, row {index}")

            self.items.append((input_ids, target_mask, int(row["label"]), index))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_collator(pad_token_id):
    def collate(items):
        ids, masks, labels, row_indices = zip(*items)
        input_ids = pad_sequence(
            [torch.tensor(row, dtype=torch.long) for row in ids],
            batch_first=True,
            padding_value=pad_token_id,
        )
        target_mask = pad_sequence(
            [torch.tensor(row, dtype=torch.float32) for row in masks],
            batch_first=True,
            padding_value=0.0,
        )
        return (
            input_ids,
            (input_ids != pad_token_id).long(),
            target_mask,
            torch.tensor(labels, dtype=torch.long),
            list(row_indices),
        )

    return collate


def build_pairs(train, mode, seed):
    labels = train.df["label"].tolist()
    lemmas = train.df["lemma"].tolist()
    literal_indices, metaphor_indices = [], []

    with PAIR_PATH.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, strict=True):
            literal_id = row["literal_row_id"]
            metaphor_id = row["metaphor_row_id"]
            if literal_id not in train.id_to_index or metaphor_id not in train.id_to_index:
                raise ValueError("Pair references a row outside train.csv.")

            left = train.id_to_index[literal_id]
            right = train.id_to_index[metaphor_id]
            if labels[left] != 0 or labels[right] != 1:
                raise ValueError(f"Wrong pair labels: {literal_id}, {metaphor_id}")
            if lemmas[left] != lemmas[right] or lemmas[left] != row["lemma"]:
                raise ValueError(f"Wrong pair lemmas: {literal_id}, {metaphor_id}")

            literal_indices.append(left)
            metaphor_indices.append(right)

    if not literal_indices:
        raise ValueError("No training pairs found.")
    if len(set(literal_indices + metaphor_indices)) != 2 * len(literal_indices):
        raise ValueError("A training row appears in more than one source pair.")

    original_metaphor = Counter(metaphor_indices)
    if mode == "random":
        rng = random.Random(seed)
        rng.shuffle(metaphor_indices)

        # Swap partners when a shuffled pair still has the same lemma.
        # Match both sides against their proposed new partners before swapping.
        for i, left in enumerate(literal_indices):
            right = metaphor_indices[i]
            if lemmas[left] != lemmas[right]:
                continue
            candidates = [
                j for j, other_left in enumerate(literal_indices)
                if i != j
                and lemmas[left] != lemmas[metaphor_indices[j]]
                and lemmas[other_left] != lemmas[right]
            ]
            if not candidates:
                raise ValueError("Cannot create a cross-lemma permutation of these pairs.")
            j = rng.choice(candidates)
            metaphor_indices[i], metaphor_indices[j] = metaphor_indices[j], right

        if Counter(metaphor_indices) != original_metaphor:
            raise RuntimeError("Random mode changed the metaphor endpoints.")
        if any(lemmas[i] == lemmas[j] for i, j in zip(literal_indices, metaphor_indices)):
            raise RuntimeError("Random mode contains a same-lemma pair.")

    return list(zip(literal_indices, metaphor_indices))


class RoBERTaMetaphorClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, target_mask):
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        mask = target_mask.unsqueeze(-1)
        target = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(target))


def forward_batch(model, batch, device):
    ids, attention, targets, labels, row_indices = batch
    logits = model(ids.to(device), attention.to(device), targets.to(device))
    return logits, labels.to(device), row_indices


def evaluate(model, loader, dataset, device):
    model.eval()
    gold, predictions, probabilities, row_indices = [], [], [], []
    loss_sum = 0.0

    with torch.inference_mode():
        for batch in loader:
            logits, labels, indices = forward_batch(model, batch, device)
            loss_sum += F.cross_entropy(logits, labels).item() * len(labels)
            gold.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
            row_indices.extend(indices)

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, predictions, average="binary", zero_division=0
    )
    metrics = {
        "loss": loss_sum / len(gold),
        "accuracy": float(accuracy_score(gold, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    table = dataset.df.iloc[row_indices].copy()
    table["prediction"] = predictions
    table["p_metaphor"] = probabilities
    return metrics, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("same_lemma", "random"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name = f"roberta_vua_lemma_rank_{args.mode}_seed{args.seed}"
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
    pairs = build_pairs(train, args.mode, args.seed)
    lemmas = train.df["lemma"].tolist()
    ids = train.df["row_id"].tolist()
    same_lemma_count = sum(lemmas[i] == lemmas[j] for i, j in pairs)

    print(f"Mode: {args.mode} | Device: {device} | Seed: {args.seed}", flush=True)
    print(f"Train: {len(train)} | Dev: {len(dev)} | Pairs: {len(pairs)}")
    print(f"Same-lemma pairs: {same_lemma_count} | Rank weight: {RANK_WEIGHT}")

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch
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
        "pairs_per_epoch": len(pairs),
        "same_lemma_pairs": same_lemma_count,
        "train_rows": len(train),
        "dev_rows": len(dev),
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LR,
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

    with pairs_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "literal_row_id", "metaphor_row_id", "literal_lemma", "metaphor_lemma"
        ])
        writer.writerows((ids[i], ids[j], lemmas[i], lemmas[j]) for i, j in pairs)

    history = []
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        pair_order = list(range(len(pairs)))
        random.Random(args.seed + epoch).shuffle(pair_order)
        ce_sum, rank_sum, rows_seen, pairs_seen = 0.0, 0.0, 0, 0

        for step, classification_items in enumerate(train_loader, start=1):
            # Every classification row and every scheduled pair is used once per epoch.
            start = (step - 1) * len(pairs) // steps_per_epoch
            end = step * len(pairs) // steps_per_epoch
            pair_indices = [
                index for pair_id in pair_order[start:end] for index in pairs[pair_id]
            ]
            items = classification_items + [train[index] for index in pair_indices]
            n_classification = len(classification_items)
            n_pairs = end - start

            optimizer.zero_grad(set_to_none=True)
            logits, labels, _ = forward_batch(model, collate(items), device)
            ce_loss = F.cross_entropy(logits[:n_classification], labels[:n_classification])

            rank_loss = ce_loss.new_zeros(())
            if n_pairs:
                pair_logits = logits[n_classification:]
                metaphor_scores = pair_logits[:, 1] - pair_logits[:, 0]
                literal_scores, figurative_scores = metaphor_scores.view(-1, 2).unbind(dim=1)
                rank_loss = F.softplus(literal_scores - figurative_scores).mean()

            loss = ce_loss + RANK_WEIGHT * rank_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            rows_seen += n_classification
            pairs_seen += n_pairs
            ce_sum += ce_loss.item() * n_classification
            rank_sum += rank_loss.item() * n_pairs

            if step % 100 == 0 or step == steps_per_epoch:
                print(
                    f"Epoch {epoch}/{EPOCHS} | Step {step}/{steps_per_epoch} | "
                    f"CE={ce_sum / rows_seen:.4f} | "
                    f"Rank={rank_sum / max(1, pairs_seen):.4f}",
                    flush=True,
                )

        if rows_seen != len(train) or pairs_seen != len(pairs):
            raise RuntimeError("The epoch did not cover all training rows and pairs.")

        metrics, predictions = evaluate(model, dev_loader, dev, device)
        history.append({
            "epoch": epoch,
            "train_ce_loss": ce_sum / rows_seen,
            "train_rank_loss": rank_sum / pairs_seen,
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
                "best_epoch": best_epoch,
                "best_dev_f1": best_f1,
                "mode": args.mode,
                "rank_weight": RANK_WEIGHT,
                "seed": args.seed,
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
    print("Pairs:", pairs_path)
    print("History:", history_path)
    print("Dev predictions:", predictions_path)
    print("Config:", config_path)
    print("Test set: NOT EVALUATED")


if __name__ == "__main__":
    main()