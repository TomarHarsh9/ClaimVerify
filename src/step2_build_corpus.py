import json
import unicodedata
from pathlib import Path

RAW_DIR = Path("data/raw/fever")
WIKI_DIR = RAW_DIR / "wiki-pages" / "wiki-pages"
if not WIKI_DIR.exists():
    WIKI_DIR = RAW_DIR / "wiki-pages"

PROCESSED_DIR = Path("data/processed")
OUT_PATH = PROCESSED_DIR / "corpus.jsonl"


def clean_title(title):
    return unicodedata.normalize("NFC", title)


def load_needed_pages():
    pages = set()
    for filename in ("train.jsonl", "dev.jsonl"):
        path = PROCESSED_DIR / filename
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                for pair in record.get("evidence_pairs", []):
                    pages.add(clean_title(pair[0]))
    return pages


def build_corpus(needed_pages):
    wiki_files = sorted(WIKI_DIR.glob("wiki-*.jsonl"))
    if not wiki_files:
        raise SystemExit(f"No wiki-*.jsonl files found in {WIKI_DIR}")

    print(f"Scanning {len(wiki_files)} files in {WIKI_DIR} ...")
    seen = set()
    found_pages = set()
    saved = 0

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for i, path in enumerate(wiki_files, start=1):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    page = json.loads(line)
                    page_id = clean_title(page["id"])
                    if page_id not in needed_pages:
                        continue

                    found_pages.add(page_id)
                    for row in page["lines"].split("\n"):
                        parts = row.split("\t")
                        if len(parts) < 2 or not parts[0].isdigit():
                            continue

                        sent_id = int(parts[0])
                        text = parts[1].strip()
                        if not text:
                            continue

                        key = (page_id, sent_id)
                        if key in seen:
                            continue

                        seen.add(key)
                        record = {
                            "page_id": page_id,
                            "sent_id": sent_id,
                            "text": text,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        saved += 1

            if i % 20 == 0 or i == len(wiki_files):
                print(f"  Done {i}/{len(wiki_files)} files")

    print(f"Pages found: {len(found_pages)}/{len(needed_pages)}")
    print(f"Saved {OUT_PATH}: {saved} sentences")


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    needed_pages = load_needed_pages()
    print(f"Unique Wikipedia pages needed: {len(needed_pages)}")
    build_corpus(needed_pages)


if __name__ == "__main__":
    main()