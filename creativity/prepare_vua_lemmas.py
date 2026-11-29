"""Add VUA corpus lemmas and create same-lemma training pairs."""

import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "metaphor_cleaned" / "VUA"
SOURCE = ROOT / "data_new" / "VUA"
OUTPUT = CLEAN.parent / "VUA-Lemma"
TRAIN_GOLD = ROOT / "naacl_flp_train_gold_labels" / "verb_tokens.csv"

FIELDS = ("verb", "sentence", "verb_idx", "label")
SPLITS = ("train", "dev", "test")
SEED = 42
MAX_PAIRS_PER_LEMMA = 20

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, strict=True)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalize_lemma(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sample_key(row):
    return row["sentence"], row["verb"], int(row["verb_idx"]), row["label"]


def source_key(row):
    index = int(row["id"].rsplit("_", 1)[1]) - 1
    return row["sentence"], row["word"], index, row["label"]


def match_source_ids(cleaned):
    with TRAIN_GOLD.open(encoding="utf-8-sig", newline="") as handle:
        label_rows = list(csv.reader(handle, strict=True))
    gold = dict(label_rows)
    if len(label_rows) != 17240 or len(gold) != 17240:
        raise ValueError("官方训练动词标签文件应有 17,240 个唯一 ID。")

    wanted = {
        sample_key(row)
        for split in ("train", "dev")
        for row in cleaned[split]
    }
    training_ids = defaultdict(list)
    for row in read_csv(SOURCE / "VUA_train.csv"):
        token_id = row["id"]
        if token_id not in gold:
            continue
        if row["label"] != gold[token_id]:
            raise ValueError(f"源表标签与官方标签不一致：{token_id}")
        key = source_key(row)
        if key in wanted:
            training_ids[key].append(token_id)

    missing = wanted - training_ids.keys()
    if missing:
        raise ValueError(f"有 {len(missing)} 条训练或验证样本无法匹配源表。")

    candidates = {
        split: [training_ids[sample_key(row)] for row in cleaned[split]]
        for split in ("train", "dev")
    }

    source_test = list(read_csv(SOURCE / "VUA_verb_test.csv"))
    if len(source_test) != 5873 or len(cleaned["test"]) != 5873:
        raise ValueError("VUA 官方测试集应有 5,873 条。")

    candidates["test"] = []
    for row, source_row in zip(cleaned["test"], source_test):
        if sample_key(row) != source_key(source_row):
            raise ValueError(f"测试样本或顺序与源表不一致：{source_row['id']}")
        candidates["test"].append([source_row["id"]])

    return candidates


def xml_token_parts(node):
    segments = node.findall(TEI + "seg")
    if segments:
        text = "".join(
            " ".join(
                (node.text or "", segment.text or "", segment.tail or "")
            ).strip()
            for segment in segments
        )
    else:
        text = node.text or ""

    text = text.replace("[", "").replace("]", "").strip()
    lemma = normalize_lemma(node.get("lemma") or "")
    if len(text.split()) > 1 and len(lemma.split()) == 1:
        text = text.replace(" ", "")
    text = re.sub(r"^[><=/](?=[A-Za-z])", "", text)
    return [(word, lemma) for word in text.split()]


def xml_sentence_tokens(sentence):
    tokens = []
    for node in sentence:
        children = list(node) if node.tag == TEI + "hi" else [node]
        for child in children:
            tokens.extend(xml_token_parts(child))
    return tokens


def load_xml_lemmas(cleaned, candidates):
    requests = defaultdict(dict)
    for split in SPLITS:
        for row, token_ids in zip(cleaned[split], candidates[split]):
            words = row["sentence"].split()
            index = int(row["verb_idx"])
            if not 0 <= index < len(words) or words[index] != row["verb"]:
                raise ValueError(f"目标词位置不正确：{split}，{token_ids[0]}")

            for token_id in token_ids:
                document, sentence_id, _ = token_id.rsplit("_", 2)
                requests[document, sentence_id][token_id] = row["sentence"], index

    tree = ElementTree.parse(SOURCE / "raw" / "VUAMC.xml")
    documents = tree.getroot().findall(f"./{TEI}text/{TEI}group/{TEI}text")
    lemmas_by_id = {}
    methods = Counter()

    for document in documents:
        document_id = document.get(XML_ID)
        for sentence in document.iter(TEI + "s"):
            requested = requests.get((document_id, sentence.get("n")))
            if not requested:
                continue

            text = next(iter(requested.values()))[0]
            if any(reference != text for reference, _ in requested.values()):
                raise ValueError(f"同一个源句 ID 对应多个句子：{document_id}")

            words = text.split()
            tokens = xml_sentence_tokens(sentence)
            xml_words = [word for word, _ in tokens]

            if words == xml_words:
                positions = {index: index for index in range(len(words))}
                method = "exact_sentence_alignment"
            else:
                positions = {}
                matcher = SequenceMatcher(None, xml_words, words, autojunk=False)
                for xml_start, csv_start, count in matcher.get_matching_blocks():
                    for offset in range(count):
                        positions[csv_start + offset] = xml_start + offset
                method = "matched_token_alignment"

            for token_id, (_, index) in requested.items():
                xml_index = positions.get(index)
                lemma = tokens[xml_index][1] if xml_index is not None else ""
                lemma_method = method

                if not lemma:
                    options = {
                        value for surface, value in tokens
                        if surface == words[index] and value
                    }
                    if len(options) != 1:
                        raise ValueError(f"无法确定词元：{token_id}，{words[index]}")
                    lemma = next(iter(options))
                    lemma_method = "unique_surface_in_source_sentence"

                lemmas_by_id[token_id] = lemma
                methods[lemma_method] += 1

    expected_ids = {
        token_id
        for sentence_requests in requests.values()
        for token_id in sentence_requests
    }
    missing = expected_ids - lemmas_by_id.keys()
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(f"XML 缺少 {len(missing)} 个目标，示例：{examples}")

    return lemmas_by_id, methods


def add_lemmas(cleaned, candidates, lemmas_by_id):
    annotated = {}
    for split in SPLITS:
        rows = []
        for number, (row, token_ids) in enumerate(
            zip(cleaned[split], candidates[split]), start=1
        ):
            options = {lemmas_by_id[token_id] for token_id in token_ids}
            if len(options) != 1:
                raise ValueError(f"源资料中的词元不一致：{split} 第 {number} 条")

            rows.append({
                **{field: row[field] for field in FIELDS},
                "lemma": next(iter(options)),
                "row_id": f"{split}_{number:05d}",
            })
        annotated[split] = rows

    return annotated


def build_training_pairs(train):
    by_lemma = defaultdict(lambda: {"0": [], "1": []})
    for row in train:
        by_lemma[row["lemma"]][row["label"]].append(row)

    rng = random.Random(SEED)
    pairs = []
    eligible_lemmas = eligible_rows = same_surface_pairs = 0

    for lemma in sorted(by_lemma):
        literal = by_lemma[lemma]["0"]
        metaphor = by_lemma[lemma]["1"]
        if not literal or not metaphor:
            continue

        eligible_lemmas += 1
        eligible_rows += len(literal) + len(metaphor)
        rng.shuffle(literal)
        rng.shuffle(metaphor)

        for left, right in zip(
            literal[:MAX_PAIRS_PER_LEMMA],
            metaphor[:MAX_PAIRS_PER_LEMMA],
        ):
            pairs.append({
                "lemma": lemma,
                "literal_row_id": left["row_id"],
                "metaphor_row_id": right["row_id"],
            })
            same_surface_pairs += left["verb"].casefold() == right["verb"].casefold()

    return pairs, {
        "training_lemmas": len(by_lemma),
        "lemmas_with_both_labels": eligible_lemmas,
        "training_rows_with_pairable_lemma": eligible_rows,
        "pairable_row_fraction": round(eligible_rows / len(train), 4),
        "pairs": len(pairs),
        "pairs_with_same_surface_form": same_surface_pairs,
        "training_rows_in_saved_pairs": 2 * len(pairs),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"输出目录已存在：{OUTPUT}")

    cleaned = {split: list(read_csv(CLEAN / f"{split}.csv")) for split in SPLITS}
    candidates = match_source_ids(cleaned)
    lemmas_by_id, methods = load_xml_lemmas(cleaned, candidates)
    annotated = add_lemmas(cleaned, candidates, lemmas_by_id)
    pairs, pair_stats = build_training_pairs(annotated["train"])

    report = {
        "seed": SEED,
        "max_pairs_per_lemma": MAX_PAIRS_PER_LEMMA,
        "lemma_source": str((SOURCE / "raw" / "VUAMC.xml").relative_to(ROOT)),
        "xml_alignment_methods_by_source_token_id": dict(methods),
        "splits": {
            split: {
                "rows": len(rows),
                "unique_lemmas": len({row["lemma"] for row in rows}),
                "literal": sum(row["label"] == "0" for row in rows),
                "metaphor": sum(row["label"] == "1" for row in rows),
            }
            for split, rows in annotated.items()
        },
        "train_pairing": pair_stats,
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    for split, rows in annotated.items():
        write_csv(OUTPUT / f"{split}.csv", FIELDS + ("lemma", "row_id"), rows)
    write_csv(
        OUTPUT / "train_pairs.csv",
        ("lemma", "literal_row_id", "metaphor_row_id"),
        pairs,
    )
    (OUTPUT / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(f"已保存到 {OUTPUT.relative_to(ROOT)}")
    print("划分条数", {split: len(rows) for split, rows in annotated.items()})
    print("含两种标签的训练词元数", pair_stats["lemmas_with_both_labels"])
    print("可配对词元覆盖的训练行数", pair_stats["training_rows_with_pairable_lemma"])
    print("保存的训练配对数", pair_stats["pairs"])


if __name__ == "__main__":
    main()