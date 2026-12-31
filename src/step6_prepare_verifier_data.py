import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

# CONFIG
# ========================
SEED = 42
DEV_FRACTION = 0.10
MIN_EXACT_CHARS = 25          # Exact normalized match threshold (catches short QA questions)
SHINGLE_WORDS = 13            # Indexing window for fast overlap search
MIN_CONTIG_WORDS = 25         # Confirmed passage overlap requires >=25 consecutive identical words

# Auto-detect Kaggle vs local E:\ClaimVerify folder
IS_KAGGLE = Path("/kaggle/input").exists()
if IS_KAGGLE:
    INPUT_ROOT = Path("/kaggle/input")
    WORK_DIR = Path("/kaggle/working")
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    INPUT_ROOT = PROJECT_ROOT / "data"
    WORK_DIR = PROJECT_ROOT / "data" / "processed"
    WORK_DIR.mkdir(parents=True, exist_ok=True)

OUT_TRAIN = WORK_DIR / "verifier_train.jsonl"
OUT_DEV = WORK_DIR / "verifier_dev.jsonl"
OUT_SUMMARY = WORK_DIR / "prep_summary.json"
RT_CACHE = WORK_DIR / "ragtruth_source_info.jsonl"

RAGTRUTH_URLS = [
    "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl",
    "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/master/dataset/source_info.jsonl",
]

t0 = time.perf_counter()

# 1. LOCATE ALL 7 INPUT FILES
def find_input(name: str, prefer_substr: str = "") -> Path:
    matches = list(INPUT_ROOT.rglob(name))
    assert matches, f"Missing file in {INPUT_ROOT}: {name}"
    if prefer_substr:
        for m in matches:
            if prefer_substr in str(m).replace("\\", "/").lower():
                return m
    return matches[0]


CORPUS_PATH = find_input("corpus.jsonl", "processed")
FEVER_TRAIN_PATH = find_input("train.jsonl", "processed")
FEVER_DEV_PATH = find_input("dev.jsonl", "processed")
STEP5_200_PATH = find_input("step5_reranked_200.jsonl", "processed")
HE_QA_PATH = find_input("qa_data.json")
HE_DIAL_PATH = find_input("dialogue_data.json")
HE_SUM_PATH = find_input("summarization_data.json")

print(f"Mode: {'Kaggle' if IS_KAGGLE else 'Local'}")
print("Resolved input files:")
for label, p in [
    ("corpus.jsonl", CORPUS_PATH),
    ("train.jsonl (FEVER)", FEVER_TRAIN_PATH),
    ("dev.jsonl (held-out)", FEVER_DEV_PATH),
    ("step5_reranked_200.jsonl", STEP5_200_PATH),
    ("qa_data.json", HE_QA_PATH),
    ("dialogue_data.json", HE_DIAL_PATH),
    ("summarization_data.json", HE_SUM_PATH),
]:
    print(f"  {label:<26} -> {p}")

# 2. HELPERS
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_text(text: str) -> str:
    return NON_ALNUM_RE.sub(" ", str(text).lower()).strip()


def load_json_or_jsonl(path: Path) -> list:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw[0] == "[":
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def extract_strings(obj) -> list[str]:
    """Recursively extracts text leaves from nested RAGTruth source_info values."""
    out = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(extract_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(extract_strings(v))
    return out


def extract_gold_pairs(row: dict) -> list[tuple[str, int]]:
    for key in ("gold_pairs", "evidence_pairs"):
        if key in row and isinstance(row[key], list):
            pairs = [
                (str(p[0]), int(p[1]))
                for p in row[key]
                if isinstance(p, (list, tuple)) and len(p) >= 2 and p[0] is not None and p[1] is not None
            ]
            if pairs:
                return pairs
    ev = row.get("evidence")
    if isinstance(ev, list):
        pairs = []
        for group in ev:
            if isinstance(group, list):
                for item in group:
                    if isinstance(item, list) and len(item) >= 4 and item[2] is not None and item[3] is not None:
                        pairs.append((str(item[2]), int(item[3])))
        return pairs
    return []


# ========================
# 3. FETCH RAGTRUTH SOURCE INFO (FOR OVERLAP FILTERING ONLY)
# ========================
rt_local = next(INPUT_ROOT.rglob("source_info.jsonl"), None)
if rt_local is not None:
    rt_path = rt_local
    print(f"\nUsing local RAGTruth source_info.jsonl -> {rt_path}")
elif RT_CACHE.exists() and RT_CACHE.stat().st_size > 1000:
    rt_path = RT_CACHE
    print(f"\nUsing cached RAGTruth source_info.jsonl -> {rt_path}")
else:
    print("\nDownloading RAGTruth source_info.jsonl from ParticleMedia/RAGTruth...")
    downloaded = False
    last_err = None
    for url in RAGTRUTH_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1000:
                raise RuntimeError(f"Unexpectedly small download ({len(data)} bytes) from {url}")
            RT_CACHE.write_bytes(data)
            rt_path = RT_CACHE
            downloaded = True
            print(f"Downloaded {len(data):,} bytes from {url}")
            break
        except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
            last_err = e
            print(f"  Failed {url}: {e}")
    if not downloaded:
        raise RuntimeError(
            "Could not download RAGTruth source_info.jsonl! "
            "Check Internet access or place source_info.jsonl inside data/. "
            f"Last error: {last_err}"
        )

rt_rows = load_json_or_jsonl(rt_path)
rt_task_counts = Counter(str(r.get("task_type", "unknown")) for r in rt_rows)
print(f"Loaded {len(rt_rows):,} RAGTruth source entries | Tasks: {dict(rt_task_counts)}")

# Build exact-text and 13-word shingle index for zero-false-positive overlap checks
rt_exact: dict[str, str] = {}
rt_docs: list[tuple[str, list[str]]] = []
rt_shingles: dict[str, list[tuple[int, int]]] = defaultdict(list)

for row in rt_rows:
    sid = str(row.get("source_id", row.get("id", "unknown")))
    candidates = []
    if "source_info" in row:
        candidates.extend(extract_strings(row["source_info"]))
    if "source" in row and isinstance(row["source"], str):
        candidates.append(row["source"])

    for text in candidates:
        norm = normalize_text(text)
        if not norm:
            continue
        if len(norm) >= MIN_EXACT_CHARS:
            rt_exact.setdefault(norm, sid)
        words = norm.split()
        if len(words) >= MIN_CONTIG_WORDS:
            doc_idx = len(rt_docs)
            rt_docs.append((sid, words))
            for i in range(0, len(words) - SHINGLE_WORDS + 1):
                gram = " ".join(words[i : i + SHINGLE_WORDS])
                rt_shingles[gram].append((doc_idx, i))

print(
    f"RAGTruth index ready | exact keys: {len(rt_exact):,} | "
    f"passages >=25w: {len(rt_docs):,} | 13-grams: {len(rt_shingles):,}"
)


def find_ragtruth_overlap(texts: list[str]) -> tuple[str | None, str | None]:
    """Returns (matched_source_id, reason) if any text overlaps RAGTruth."""
    for t in texts:
        norm = normalize_text(t)
        if not norm:
            continue
        if len(norm) >= MIN_EXACT_CHARS and norm in rt_exact:
            return rt_exact[norm], "exact_norm"
        words = norm.split()
        if len(words) < MIN_CONTIG_WORDS:
            continue
        for hi in range(0, len(words) - SHINGLE_WORDS + 1, SHINGLE_WORDS):
            gram = " ".join(words[hi : hi + SHINGLE_WORDS])
            hits = rt_shingles.get(gram)
            if not hits:
                continue
            for doc_idx, ri in hits:
                sid, r_words = rt_docs[doc_idx]
                left = 0
                while hi - left - 1 >= 0 and ri - left - 1 >= 0 and words[hi - left - 1] == r_words[ri - left - 1]:
                    left += 1
                right = SHINGLE_WORDS
                while hi + right < len(words) and ri + right < len(r_words) and words[hi + right] == r_words[ri + right]:
                    right += 1
                if left + right >= MIN_CONTIG_WORDS:
                    return sid, f"contig_{left + right}w"
    return None, None


# 4. PROCESS HALUEVAL (FILTER RAGTRUTH OVERLAP & SPLIT PAIRS)
print("\n=== Processing HaluEval ===")
halu_records = []
halu_stats = {}
overlap_samples = []


def process_halueval_file(task: str, path: Path):
    rows = load_json_or_jsonl(path)
    kept_pairs = 0
    dropped_overlap = 0
    dropped_empty = 0

    for row in rows:
        if task == "qa":
            knowledge = str(row.get("knowledge", "")).strip()
            question = str(row.get("question", "")).strip()
            evidence = f"{knowledge} Question: {question}".strip() if question else knowledge
            right_txt = str(row.get("right_answer", "")).strip()
            wrong_txt = str(row.get("hallucinated_answer", "")).strip()
            overlap_texts = [knowledge, question]
            group_basis = f"{question}||{knowledge}"
        elif task == "dialogue":
            knowledge = str(row.get("knowledge", "")).strip()
            history = str(row.get("dialogue_history", "")).strip()
            evidence = f"{knowledge}\n{history}".strip() if history else knowledge
            right_txt = str(row.get("right_response", "")).strip()
            wrong_txt = str(row.get("hallucinated_response", "")).strip()
            overlap_texts = [knowledge, history]
            group_basis = f"{knowledge}||{history}"
        elif task == "summarization":
            doc = str(row.get("document", "")).strip()
            evidence = doc
            right_txt = str(row.get("right_summary", "")).strip()
            wrong_txt = str(row.get("hallucinated_summary", "")).strip()
            overlap_texts = [doc]
            group_basis = doc
        else:
            raise ValueError(task)

        if not evidence or not right_txt or not wrong_txt:
            dropped_empty += 1
            continue

        sid, reason = find_ragtruth_overlap(overlap_texts)
        if sid is not None:
            dropped_overlap += 1
            if len(overlap_samples) < 5:
                overlap_samples.append({
                    "task": task,
                    "ragtruth_source_id": sid,
                    "reason": reason,
                    "preview": evidence[:100].replace("\n", " "),
                })
            continue

        g_hash = hashlib.md5(normalize_text(group_basis).encode("utf-8")).hexdigest()[:16]
        gid = f"he_{task}_{g_hash}"
        src_name = f"halueval_{task}"
        halu_records.append({"source": src_name, "group_id": gid, "evidence": evidence, "claim": right_txt, "label": 0})
        halu_records.append({"source": src_name, "group_id": gid, "evidence": evidence, "claim": wrong_txt, "label": 1})
        kept_pairs += 1

    halu_stats[task] = {
        "raw_pairs": len(rows),
        "dropped_ragtruth_overlap": dropped_overlap,
        "dropped_empty": dropped_empty,
        "kept_pairs": kept_pairs,
        "kept_rows": kept_pairs * 2,
    }
    print(
        f"  [{task:<13}] raw={len(rows):,} | dropped_overlap={dropped_overlap:,} | "
        f"dropped_empty={dropped_empty:,} | kept_pairs={kept_pairs:,} ({kept_pairs * 2:,} rows)"
    )


process_halueval_file("qa", HE_QA_PATH)
process_halueval_file("dialogue", HE_DIAL_PATH)
process_halueval_file("summarization", HE_SUM_PATH)

total_he_dropped = sum(v["dropped_ragtruth_overlap"] for v in halu_stats.values())
print(f"Total HaluEval rows kept: {len(halu_records):,} | Total overlap pairs dropped: {total_he_dropped:,}")
if overlap_samples:
    print("Sample dropped overlaps:")
    for s in overlap_samples:
        print(f"  - [{s['task']}] matched RAGTruth {s['ragtruth_source_id']} ({s['reason']}): {s['preview']}...")

# 5. PROCESS FEVER train.jsonl ONLY (HOLD OUT dev.jsonl!)
print("\n=== Processing FEVER train.jsonl (dev.jsonl kept strictly held out) ===")
corpus_map = {}
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        corpus_map[(str(row["page_id"]), int(row["sent_id"]))] = row["text"]
print(f"Loaded {len(corpus_map):,} Wikipedia sentences from corpus.jsonl")

fever_raw = load_json_or_jsonl(FEVER_TRAIN_PATH)
fever_records = []
skipped_nei = 0
skipped_no_ev = 0
LABEL_MAP = {"SUPPORTS": 0, "REFUTES": 1}

for row in fever_raw:
    lbl = str(row.get("label", "")).upper().strip()
    if lbl not in LABEL_MAP:
        skipped_nei += 1
        continue
    pairs = extract_gold_pairs(row)
    seen, sents = set(), []
    for key in pairs:
        if key in corpus_map and key not in seen:
            sents.append(corpus_map[key])
            seen.add(key)
    if not sents:
        skipped_no_ev += 1
        continue
    claim = str(row["claim"]).strip()
    g_hash = hashlib.md5(normalize_text(claim).encode("utf-8")).hexdigest()[:16]
    fever_records.append({
        "source": "fever",
        "group_id": f"fever_{g_hash}",
        "evidence": " ".join(sents),
        "claim": claim,
        "label": LABEL_MAP[lbl],
    })

print(
    f"FEVER train.jsonl | raw={len(fever_raw):,} | usable={len(fever_records):,} | "
    f"skipped_NEI={skipped_nei:,} | skipped_missing_ev={skipped_no_ev:,} | "
    f"SUPPORTS={sum(r['label'] == 0 for r in fever_records):,} | "
    f"REFUTES={sum(r['label'] == 1 for r in fever_records):,}"
)

# 6. COMBINED 90/10 GROUPED SPLIT (SEED = 42)
all_records = fever_records + halu_records
groups = defaultdict(list)
for rec in all_records:
    groups[rec["group_id"]].append(rec)

group_ids = sorted(groups.keys())
rng = random.Random(SEED)
rng.shuffle(group_ids)

target_dev = round(len(all_records) * DEV_FRACTION)
dev_records, train_records = [], []
dev_gids, train_gids = set(), set()

for gid in group_ids:
    bucket = groups[gid]
    if len(dev_records) < target_dev:
        dev_records.extend(bucket)
        dev_gids.add(gid)
    else:
        train_records.extend(bucket)
        train_gids.add(gid)

assert dev_gids.isdisjoint(train_gids), "FATAL: Group leakage detected between train and dev!"

rng.shuffle(train_records)
rng.shuffle(dev_records)

heldout_dev_claims = {normalize_text(r.get("claim", "")) for r in load_json_or_jsonl(FEVER_DEV_PATH) if r.get("claim")}
step5_200_claims = {normalize_text(r.get("claim", "")) for r in load_json_or_jsonl(STEP5_200_PATH) if r.get("claim")}

tr_fever_claims = {normalize_text(r["claim"]) for r in train_records if r["source"] == "fever"}
dv_fever_claims = {normalize_text(r["claim"]) for r in dev_records if r["source"] == "fever"}
overlap_dev = len((tr_fever_claims | dv_fever_claims) & heldout_dev_claims)
overlap_200 = len((tr_fever_claims | dv_fever_claims) & step5_200_claims)

# 7. WRITE OUTPUTS & PRINT SUMMARY
def write_jsonl(path: Path, rows: list):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write_jsonl(OUT_TRAIN, train_records)
write_jsonl(OUT_DEV, dev_records)

tr_ent_pct = 100.0 * sum(r["label"] == 0 for r in train_records) / len(train_records)
dv_ent_pct = 100.0 * sum(r["label"] == 0 for r in dev_records) / len(dev_records)

summary = {
    "seed": SEED,
    "dev_fraction_target": DEV_FRACTION,
    "fever_raw": len(fever_raw),
    "fever_usable": len(fever_records),
    "fever_skipped_nei": skipped_nei,
    "fever_skipped_missing_ev": skipped_no_ev,
    "ragtruth_source_rows": len(rt_rows),
    "ragtruth_tasks": dict(rt_task_counts),
    "halueval_stats": halu_stats,
    "halueval_total_rows": len(halu_records),
    "halueval_total_overlap_dropped": total_he_dropped,
    "combined_total": len(all_records),
    "train_rows": len(train_records),
    "dev_rows": len(dev_records),
    "train_entailment_pct": round(tr_ent_pct, 2),
    "dev_entailment_pct": round(dv_ent_pct, 2),
    "train_by_source": dict(Counter(r["source"] for r in train_records)),
    "dev_by_source": dict(Counter(r["source"] for r in dev_records)),
    "group_overlap_train_vs_dev": 0,
    "fever_claim_overlap_vs_heldout_dev": overlap_dev,
    "fever_claim_overlap_vs_step5_200": overlap_200,
}
OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

elapsed = time.perf_counter() - t0
print("\n=== FINAL UNIFIED POOL SUMMARY ===")
print(f"Combined pool: {len(all_records):,} rows (FEVER: {len(fever_records):,} | HaluEval: {len(halu_records):,})")
print(f"Train split:   {len(train_records):,} rows ({100.0 * len(train_records)/len(all_records):.2f}%) | entailment: {tr_ent_pct:.2f}%")
print(f"Dev split:     {len(dev_records):,} rows ({100.0 * len(dev_records)/len(all_records):.2f}%) | entailment: {dv_ent_pct:.2f}%")
print(f"Train sources: {summary['train_by_source']}")
print(f"Dev sources:   {summary['dev_by_source']}")
print("Group overlap (verifier_train vs verifier_dev): 0 (asserted)")
print(f"Claim overlap vs held-out dev.jsonl: {overlap_dev} | vs step5_reranked_200: {overlap_200}")
print(
    f"\nSaved:\n"
    f"  {OUT_TRAIN} ({OUT_TRAIN.stat().st_size / 1e6:.1f} MB)\n"
    f"  {OUT_DEV} ({OUT_DEV.stat().st_size / 1e6:.1f} MB)\n"
    f"  {OUT_SUMMARY}"
)
print(f"Elapsed: {elapsed:.1f} s")