import csv
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma" / "train.csv"
OUTPUT = ROOT / "results" / "vua_context_pairs_seed42"

MODEL_NAME = "roberta-base"
SEED = 42
RANDOM_PAIR_SEED = 43
BATCH_SIZE = 32
MAX_LENGTH = 256

FIELDS = (
    "lemma", "word_form", "literal_row_id",
    "metaphor_row_id", "context_similarity",
)


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def select_endpoints():
    groups = defaultdict(lambda: {"0": [], "1": []})
    seen_ids = set()

    with TRAIN.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, strict=True):
            row_id = row["row_id"]
            key = normalize(row["lemma"]), normalize(row["verb"])
            label = row["label"]

            if not row_id or row_id in seen_ids or not all(key) or label not in {"0", "1"}:
                raise ValueError(f"Invalid training row: {row_id}")

            seen_ids.add(row_id)
            groups[key][label].append(row)

    rng = random.Random(SEED)
    selected = []
    for key, labels in sorted(groups.items()):
        count = min(len(labels["0"]), len(labels["1"]))
        if count >= 2:
            selected.append((
                key,
                rng.sample(labels["0"], count),
                rng.sample(labels["1"], count),
            ))

    if not selected:
        raise ValueError("No word-form groups have at least two rows per label.")

    return selected


def encode_contexts(rows):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    encoder = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer has no mask token.")

    print(f"Encoding {len(rows):,} masked contexts on {device}", flush=True)
    embeddings = {}

    with torch.inference_mode():
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            texts = []

            for row in batch:
                words = row["sentence"].split()
                index = int(row["verb_idx"])
                if not 0 <= index < len(words) or words[index] != row["verb"]:
                    raise ValueError(f"Target index mismatch: {row['row_id']}")

                words[index] = tokenizer.mask_token
                texts.append(" ".join(words))

            inputs = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)

            mask = inputs["input_ids"].eq(tokenizer.mask_token_id)
            if not torch.all(mask.sum(dim=1) == 1).item():
                raise ValueError(f"Expected one mask per sentence in batch {start}.")

            hidden = encoder(**inputs).last_hidden_state.float()
            vectors = F.normalize(hidden[mask], dim=1).cpu().numpy()
            embeddings.update(
                (row["row_id"], vector) for row, vector in zip(batch, vectors)
            )

    return embeddings


def build_manifests(groups, embeddings):
    rng = random.Random(RANDOM_PAIR_SEED)
    matched, random_pairs = [], []

    for (lemma, form), literals, metaphors in groups:
        left = np.stack([embeddings[row["row_id"]] for row in literals])
        right = np.stack([embeddings[row["row_id"]] for row in metaphors])
        similarity = left @ right.T

        row_indices, columns = linear_sum_assignment(similarity, maximize=True)
        matched_partners = dict(zip(row_indices, columns))

        random_partners = list(range(len(metaphors)))
        rng.shuffle(random_partners)

        for i, literal in enumerate(literals):
            for manifest, j in (
                (matched, matched_partners[i]),
                (random_pairs, random_partners[i]),
            ):
                manifest.append({
                    "lemma": lemma,
                    "word_form": form,
                    "literal_row_id": literal["row_id"],
                    "metaphor_row_id": metaphors[j]["row_id"],
                    "context_similarity": float(similarity[i, j]),
                })

    for side in ("literal_row_id", "metaphor_row_id"):
        if sorted(row[side] for row in matched) != sorted(
            row[side] for row in random_pairs
        ):
            raise RuntimeError(f"Pairing modes use different endpoints: {side}")

    return matched, random_pairs


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Output directory already exists: {OUTPUT}")

    groups = select_endpoints()
    rows = [row for _, left, right in groups for row in left + right]
    embeddings = encode_contexts(rows)
    matched, random_pairs = build_manifests(groups, embeddings)

    OUTPUT.mkdir(parents=True, exist_ok=False)
    for filename, manifest in (
        ("context_matched.csv", matched),
        ("same_form_random.csv", random_pairs),
    ):
        with (OUTPUT / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(manifest)

    report = {
        "model": MODEL_NAME,
        "endpoint_seed": SEED,
        "random_pair_seed": RANDOM_PAIR_SEED,
        "word_form_groups": len(groups),
        "pairs_per_mode": len(matched),
        "training_rows_used_in_pairs": len(rows),
        "identical_pairs_in_both_modes": sum(
            a["metaphor_row_id"] == b["metaphor_row_id"]
            for a, b in zip(matched, random_pairs)
        ),
        "matched_mean_similarity": sum(
            row["context_similarity"] for row in matched
        ) / len(matched),
        "random_mean_similarity": sum(
            row["context_similarity"] for row in random_pairs
        ) / len(random_pairs),
    }
    (OUTPUT / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nSaved to {OUTPUT.relative_to(ROOT)}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()