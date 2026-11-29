import csv
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "metaphor_cleaned" / "VUA-Lemma" / "train.csv"


def normalize(word):
    return unicodedata.normalize("NFKC", word).strip().casefold()


def main():
    groups = defaultdict(Counter)
    total_rows = 0

    with TRAIN.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, strict=True):
            lemma = normalize(row["lemma"])
            form = normalize(row["verb"])
            label = row["label"]

            if not lemma or not form or label not in {"0", "1"}:
                raise ValueError(f"Invalid training row: {row['row_id']}")

            groups[lemma, form][label] += 1
            total_rows += 1

    both_labels = [
        counts for counts in groups.values()
        if counts["0"] >= 1 and counts["1"] >= 1
    ]
    can_swap = [
        counts for counts in both_labels
        if counts["0"] >= 2 and counts["1"] >= 2
    ]

    covered_rows = sum(counts["0"] + counts["1"] for counts in can_swap)
    max_pairs = sum(min(counts["0"], counts["1"]) for counts in can_swap)

    print(f"训练样本总数                 {total_rows:,}")
    print(f"词元＋词形分组数             {len(groups):,}")
    print(f"同时含字面和隐喻的组数       {len(both_labels):,}")
    print(f"两类各至少两句的组数         {len(can_swap):,}")
    print(f"可换搭档的组覆盖的训练行数   {covered_rows:,}")
    print(f"这些组最多能形成的一对一配对 {max_pairs:,}")


if __name__ == "__main__":
    main()