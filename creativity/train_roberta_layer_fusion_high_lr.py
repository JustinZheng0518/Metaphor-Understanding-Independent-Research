"""Train RoBERTa layer fusion with a separate learning rate for layer weights."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma"
TRAIN_PATH = DATA_DIR / "train.csv"
DEV_PATH = DATA_DIR / "dev.csv"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"

NAME = "roberta_vua_lemma_layer_fusion_high_lr"
MODEL_NAME = "roberta-base"
FUSION_LAYERS = (-4, -3, -2, -1)

SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 4
PATIENCE = 2
LR = 2e-5
FUSION_LR = 1e-3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1


class VUADataset(Dataset):
    def __init__(self, path, tokenizer):
        self.df = pd.read_csv(path, encoding="utf-8").reset_index(drop=True)
        if not set(self.df["label"].unique()).issubset({0, 1}):
            raise ValueError(f"Invalid label values in {path}")

        self.items = []
        self.centered_count = 0
        available = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)

        for index, row in self.df.iterrows():
            words = str(row["sentence"]).split()
            target_index = int(row["verb_idx"])
            label = int(row["label"])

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
                i for i, word_id in enumerate(word_ids)
                if word_id == target_index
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

            self.items.append((input_ids, target_mask, label, index))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_collator(pad_token_id):
    def collate(batch):
        ids, masks, labels, row_ids = zip(*batch)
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
        return {
            "input_ids": input_ids,
            "attention_mask": (input_ids != pad_token_id).long(),
            "target_mask": target_mask,
            "labels": torch.tensor(labels, dtype=torch.long),
            "row_ids": list(row_ids),
        }

    return collate


class RoBERTaLayerFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.layer_logits = nn.Parameter(torch.zeros(len(FUSION_LAYERS)))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, target_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        mask = target_mask.unsqueeze(-1)
        target_count = mask.sum(dim=1).clamp(min=1.0)
        layer_vectors = torch.stack(
            [
                (outputs.hidden_states[layer] * mask).sum(dim=1) / target_count
                for layer in FUSION_LAYERS
            ],
            dim=1,
        )

        weights = torch.softmax(self.layer_logits, dim=0).view(1, -1, 1)
        target_vector = (layer_vectors * weights).sum(dim=1)
        return self.classifier(self.dropout(target_vector))


def forward_batch(model, batch, device):
    return model(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["target_mask"].to(device),
    )


def evaluate(model, loader, dataset, criterion, device):
    model.eval()
    gold, predictions, probabilities, row_ids = [], [], [], []
    loss_sum = 0.0

    with torch.inference_mode():
        for batch in loader:
            labels = batch["labels"].to(device)
            logits = forward_batch(model, batch, device)
            loss_sum += criterion(logits, labels).item() * len(labels)

            gold.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
            row_ids.extend(batch["row_ids"])

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, predictions, average="binary", zero_division=0
    )
    metrics = {
        "loss": loss_sum / len(gold),
        "accuracy": float(accuracy_score(gold, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "predicted_metaphors": sum(predictions),
    }

    prediction_table = dataset.df.iloc[row_ids].copy()
    prediction_table["prediction"] = predictions
    prediction_table["p_metaphor"] = probabilities
    return metrics, prediction_table


def main():
    config_path = RESULTS_DIR / f"{NAME}_config.json"
    history_path = RESULTS_DIR / f"{NAME}_history.csv"
    predictions_path = RESULTS_DIR / f"{NAME}_dev_predictions.csv"
    checkpoint_path = CKPT_DIR / f"{NAME}_best.pt"

    for path in (config_path, history_path, predictions_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}. Change NAME for a separate run."
            )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n===== RUN CONFIG =====", flush=True)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_NAME)
    print("Fusion layers:", FUSION_LAYERS)
    print("Batch size:", BATCH_SIZE)
    print("Backbone and classifier learning rate:", LR)
    print("Layer fusion learning rate:", FUSION_LR)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=True, add_prefix_space=True
    )
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected a fast RoBERTa tokenizer with two special tokens.")

    print("\n===== DATA PREPARATION =====", flush=True)
    train_dataset = VUADataset(TRAIN_PATH, tokenizer)
    dev_dataset = VUADataset(DEV_PATH, tokenizer)
    print("Train:", len(train_dataset))
    print("Dev:", len(dev_dataset))
    print("Target-centered train:", train_dataset.centered_count)
    print("Target-centered dev:", dev_dataset.centered_count)

    collate = make_collator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    model = RoBERTaLayerFusion().to(device)
    criterion = nn.CrossEntropyLoss()

    base_params = [
        parameter for parameter in model.parameters()
        if parameter is not model.layer_logits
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
        "experiment": "vua_layer_fusion_high_lr",
        "model": MODEL_NAME,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs_max": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LR,
        "fusion_learning_rate": FUSION_LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "pooling": "target_subword_mean_then_learned_layer_fusion",
        "fusion_layers": list(FUSION_LAYERS),
        "train_file": TRAIN_PATH.relative_to(ROOT).as_posix(),
        "dev_file": DEV_PATH.relative_to(ROOT).as_posix(),
        "train_sha256": hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256(DEV_PATH.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "note": "Cleaned VUA-Lemma split. Training and development only.",
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    history = []
    print("\n===== FULL TRAINING =====", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, seen = 0.0, 0

        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(forward_batch(model, batch, device), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            seen += len(labels)
            loss_sum += loss.item() * len(labels)
            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | "
                    f"Train Loss {loss_sum / seen:.4f}",
                    flush=True,
                )

        metrics, predictions = evaluate(
            model, dev_loader, dev_dataset, criterion, device
        )
        weights = torch.softmax(model.layer_logits.detach(), dim=0).cpu().tolist()
        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / seen,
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
                "best_epoch": best_epoch,
                "best_dev_f1": best_f1,
                "model_name": MODEL_NAME,
                "fusion_layers": list(FUSION_LAYERS),
                "layer_weights": weights,
                "fusion_learning_rate": FUSION_LR,
            }, checkpoint_path)
            predictions.to_csv(predictions_path, index=False, encoding="utf-8")
            print("Saved best checkpoint!", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.", flush=True)
                break

    print("\n===== TRAINING COMPLETE =====")
    print("Best Dev F1:", round(best_f1, 4))
    print("Best epoch:", best_epoch)
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Dev predictions:", predictions_path)
    print("Config:", config_path)
    print("Test set: NOT EVALUATED")


if __name__ == "__main__":
    main()