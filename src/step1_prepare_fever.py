import json
import unicodedata
from pathlib import Path

RAW_DIR = Path("data/raw/fever")
WIKI_DIR = RAW_DIR / "wiki-pages" / "wiki-pages"
if not WIKI_DIR.exists():
    WIKI_DIR = RAW_DIR / "wiki-pages"
OUT_DIR = Path("data/processed")


def clean_title(title):
    return unicodedata.normalize("NFC", title)


def get_pointers(evidence_sets):
    pointers = []
    seen = set()
    for ev_set in evidence_sets:
        for item in ev_set:
            page_id, sent_id = item[2], item[3]
            if page_id is not None and sent_id is not None:
                key = (clean_title(page_id), int(sent_id))
                if key not in seen:
                    seen.add(key)
                    pointers.append(key)
    return pointers


def load_claims(filename, needed_pages):
    rows = []
    with open(RAW_DIR / filename, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            label = record["label"]

            if label == "NOT ENOUGH INFO":
                pointers = []
            else:
                pointers = get_pointers(record.get("evidence", []))
                for page_id, sent_id in pointers:
                    needed_pages.setdefault(page_id, set()).add(sent_id)

            rows.append({
                "id": record["id"],
                "claim": record["claim"],
                "label": label,
                "pointers": pointers,
            })

    print(f"Loaded {filename}: {len(rows)} claims")
    return rows


def load_wiki_sentences(needed_pages):
    wiki_files = sorted(WIKI_DIR.glob("wiki-*.jsonl"))
    if not wiki_files:
        raise SystemExit(f"No wiki-*.jsonl files found in {WIKI_DIR}")

    print(f"Scanning {len(wiki_files)} files in {WIKI_DIR} ...")
    lookup = {}

    for i, path in enumerate(wiki_files, start=1):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                page = json.loads(line)
                page_id = clean_title(page["id"])
                if page_id not in needed_pages:
                    continue

                wanted = needed_pages[page_id]
                for row in page["lines"].split("\n"):
                    parts = row.split("\t")
                    if len(parts) < 2 or not parts[0].isdigit():
                        continue
                    sent_id = int(parts[0])
                    if sent_id in wanted:
                        text = parts[1].strip()
                        if text:
                            lookup[(page_id, sent_id)] = text

        if i % 20 == 0 or i == len(wiki_files):
            print(f"  Done {i}/{len(wiki_files)} files")

    return lookup


def save_file(filename, rows, lookup):
    out_path = OUT_DIR / filename
    saved = 0
    nei = 0
    skipped = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            if row["label"] == "NOT ENOUGH INFO":
                record = {
                    "id": row["id"],
                    "claim": row["claim"],
                    "label": row["label"],
                    "evidence": None,
                    "evidence_pairs": [],
                }
                nei += 1
            else:
                texts = []
                pairs = []
                for key in row["pointers"]:
                    if key in lookup:
                        texts.append(lookup[key])
                        pairs.append(list(key))

                if not texts:
                    skipped += 1
                    continue

                record = {
                    "id": row["id"],
                    "claim": row["claim"],
                    "label": row["label"],
                    "evidence": " ".join(texts),
                    "evidence_pairs": pairs,
                }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1

    print(f"Saved {out_path}: {saved} rows ({nei} NEI, {skipped} skipped)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    needed_pages = {}

    train_rows = load_claims("train.jsonl", needed_pages)
    dev_rows = load_claims("dev.jsonl", needed_pages)
    print(f"Unique Wikipedia pages needed: {len(needed_pages)}")

    lookup = load_wiki_sentences(needed_pages)
    print(f"Unique sentences found: {len(lookup)}")

    save_file("train.jsonl", train_rows, lookup)
    save_file("dev.jsonl", dev_rows, lookup)


if __name__ == "__main__":
    main()