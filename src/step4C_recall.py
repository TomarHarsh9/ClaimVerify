import json
import random
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(r"E:\ClaimVerify\data\processed")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
INDEX_PATH = DATA_DIR / "corpus.index"
DEV_PATH = DATA_DIR / "dev.jsonl"
OUT_PATH = DATA_DIR / "step4b_candidates.jsonl"

MAX_CLAIMS = 200
TOP_K = 20
BATCH_SIZE = 16
SEED = 42


def parse_gold_pairs(raw_pairs):
    """Convert raw evidence_pairs entries into a set of (page_id, sent_id) tuples."""
    pairs = set()
    for item in raw_pairs or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.add((str(item[0]), int(item[1])))
        elif isinstance(item, dict):
            pid = item.get("page_id") or item.get("page") or item.get("title")
            sid = item.get("sent_id") if "sent_id" in item else item.get("sentence_id")
            if pid is not None and sid is not None:
                pairs.add((str(pid), int(sid)))
    return pairs


# 1. Load corpus keys in exact index order (line i <-> vector i)
print("Loading corpus keys...")
corpus_keys = []
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        corpus_keys.append((str(row["page_id"]), int(row["sent_id"])))
corpus_key_set = set(corpus_keys)
print(f"Loaded {len(corpus_keys):,} corpus keys")

# 2. Load FAISS index
index = faiss.read_index(str(INDEX_PATH))
assert index.ntotal == len(corpus_keys), "Mismatch between corpus.jsonl and corpus.index!"

# 3. Read dev.jsonl and keep only SUPPORTS / REFUTES rows with evidence_pairs
valid_claims = []
skipped_nei = 0
first_raw_example = None

with open(DEV_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        raw_pairs = row.get("evidence_pairs") or []
        if row.get("label") == "NOT ENOUGH INFO" or not raw_pairs:
            skipped_nei += 1
            continue
        if first_raw_example is None:
            first_raw_example = raw_pairs
        gold = parse_gold_pairs(raw_pairs)
        if gold:
            valid_claims.append({
                "id": row["id"],
                "claim": row["claim"],
                "label": row["label"],
                "gold_pairs": gold,
            })

print(f"dev.jsonl usable claims: {len(valid_claims):,} (skipped NEI/empty: {skipped_nei:,})")
print(f"Sample raw evidence_pairs: {first_raw_example}")

# Safety check: verify gold pairs actually align with corpus.jsonl keys
if not valid_claims:
    raise SystemExit("No valid claims with parsed evidence_pairs found. Share the sample above.")

matched_any = sum(1 for c in valid_claims if any(p in corpus_key_set for p in c["gold_pairs"]))
print(f"Claims with >=1 gold sentence in corpus.jsonl: {matched_any:,}/{len(valid_claims):,}")
if matched_any == 0:
    raise SystemExit(
        "STOP: 0 gold pairs matched corpus.jsonl! Paste the 'Sample raw evidence_pairs' line above."
    )

# 4. Sample MAX_CLAIMS claims deterministically
rng = random.Random(SEED)
rng.shuffle(valid_claims)
sample = valid_claims[:MAX_CLAIMS]
print(f"\nEvaluating {len(sample)} claims (seed={SEED})...")

# 5. Encode claims with BAAI/bge-large-en-v1.5 and search FAISS
model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
t0 = time.perf_counter()

q_vecs = model.encode(
    [c["claim"] for c in sample],
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True,
)
q_vecs = np.ascontiguousarray(q_vecs, dtype="float32")
scores, ids = index.search(q_vecs, TOP_K)
elapsed = time.perf_counter() - t0
print(f"Encoded + searched {len(sample)} claims in {elapsed:.1f} s")

# 6. Compute Recall@K (hit = at least 1 gold sentence inside top-K)
ks = [1, 5, 10, 20]
hits = {k: 0 for k in ks}

with open(OUT_PATH, "w", encoding="utf-8") as out_f:
    for i, c in enumerate(sample):
        retrieved_keys = [corpus_keys[int(idx)] for idx in ids[i]]
        for k in ks:
            if any(key in c["gold_pairs"] for key in retrieved_keys[:k]):
                hits[k] += 1

        out_f.write(json.dumps({
            "id": c["id"],
            "claim": c["claim"],
            "label": c["label"],
            "gold_pairs": [list(p) for p in sorted(c["gold_pairs"])],
            "candidate_ids": [int(x) for x in ids[i]],
            "candidate_scores": [round(float(s), 4) for s in scores[i]],
        }) + "\n")

n = len(sample)
print("\n--- FAISS-only Recall@K ---")
for k in ks:
    print(f"  Recall@{k:<2}: {hits[k]:>3}/{n} = {100.0 * hits[k] / n:.1f}%")
print(f"\nSaved top-{TOP_K} candidates for Step 5 -> {OUT_PATH}")