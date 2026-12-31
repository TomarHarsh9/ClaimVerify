import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

DATA_DIR = Path(r"E:\ClaimVerify\data\processed")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
CANDIDATES_PATH = DATA_DIR / "step4b_candidates.jsonl"
OUT_PATH = DATA_DIR / "step5_reranked.jsonl"

MODEL_NAME = "BAAI/bge-reranker-large"
MAX_CLAIMS = 50  # Start with 50 on CPU; bump to 200 if fast enough
KEEP_TOP = 5
BATCH_SIZE = 10
MAX_LENGTH = 512

# 1. Load corpus text and (page_id, sent_id) keys in index order
print("Loading corpus.jsonl...")
corpus_keys = []
corpus_texts = []
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        corpus_keys.append((str(row["page_id"]), int(row["sent_id"])))
        corpus_texts.append(row["text"])
print(f"Loaded {len(corpus_texts):,} sentences")

# 2. Load top-20 candidates saved by Step 4B
records = []
with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))
records = records[:MAX_CLAIMS]
print(f"Loaded {len(records)} claims from {CANDIDATES_PATH.name}")

# 3. Load cross-encoder reranker on CPU
print(f"Loading {MODEL_NAME} (max_length={MAX_LENGTH}) on CPU...")
reranker = CrossEncoder(MODEL_NAME, max_length=MAX_LENGTH, device="cpu")
print("Ready! Reranking top-20 -> top-5...\n")

ks = [1, 5, 10, 20]
faiss_hits = {k: 0 for k in ks}
rerank_hits = {k: 0 for k in ks}
t0 = time.perf_counter()
first_example = None

with open(OUT_PATH, "w", encoding="utf-8") as out_f:
    for i, rec in enumerate(records, start=1):
        claim = rec["claim"]
        gold = {(str(p[0]), int(p[1])) for p in rec["gold_pairs"]}
        cand_ids = [int(x) for x in rec["candidate_ids"]]
        cand_scores = [float(s) for s in rec["candidate_scores"]]

        # Score ONLY these 20 (claim, sentence) pairs independently
        pairs = [[claim, corpus_texts[idx]] for idx in cand_ids]
        r_scores = np.asarray(
            reranker.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False),
            dtype="float64",
        ).reshape(-1)
        order = np.argsort(-r_scores)
        reranked_ids = [cand_ids[j] for j in order]

        # Compare Recall@K before (FAISS) vs after (Reranker)
        faiss_keys = [corpus_keys[idx] for idx in cand_ids]
        rerank_keys = [corpus_keys[idx] for idx in reranked_ids]
        for k in ks:
            if any(key in gold for key in faiss_keys[:k]):
                faiss_hits[k] += 1
            if any(key in gold for key in rerank_keys[:k]):
                rerank_hits[k] += 1

        if first_example is None:
            first_example = (
                claim, gold, cand_ids[:3], cand_scores[:3], reranked_ids[:3], r_scores, order[:3]
            )

        # Save top-5 reranked sentences for Step 6 (DeBERTa NLI verifier)
        top5 = []
        for j in order[:KEEP_TOP]:
            cid = cand_ids[j]
            pid, sid = corpus_keys[cid]
            top5.append({
                "idx": cid,
                "page_id": pid,
                "sent_id": sid,
                "text": corpus_texts[cid],
                "faiss_score": round(cand_scores[j], 4),
                "rerank_score": round(float(r_scores[j]), 4),
            })

        out_f.write(json.dumps({
            "id": rec["id"],
            "claim": claim,
            "label": rec["label"],
            "gold_pairs": rec["gold_pairs"],
            "top5": top5,
        }) + "\n")

        if i % 5 == 0 or i == len(records):
            elapsed = time.perf_counter() - t0
            rate = i / elapsed
            eta = (len(records) - i) / rate if rate > 0 else 0
            print(f"  [{i:>3}/{len(records)}] elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s")

# Sanity check: reranking only reorders the same 20 candidates
assert rerank_hits[20] == faiss_hits[20], "Recall@20 must not change during reranking!"

n = len(records)
print(f"\n--- Recall@K Comparison (same {n} claims) ---")
print(f"{'Metric':<10} {'FAISS-only':>12} {'+ Reranker':>12} {'Change':>10}")
for k in ks:
    f_pct = 100.0 * faiss_hits[k] / n
    r_pct = 100.0 * rerank_hits[k] / n
    diff = r_pct - f_pct
    print(f"Recall@{k:<3} {f_pct:>11.1f}% {r_pct:>11.1f}% {diff:>+9.1f}%")

if first_example is not None:
    claim, gold, f_top3, f_top3_scores, r_top3, r_scores, r_order = first_example
    print(f"\nSample claim: {claim}")
    print(f"Gold: {sorted(gold)}")
    print("  Before (FAISS top-3):")
    for rank, (score, idx) in enumerate(zip(f_top3_scores, f_top3), start=1):
        tag = " [GOLD]" if corpus_keys[idx] in gold else ""
        print(f"    {rank}. [{score:.3f}] ({corpus_keys[idx][0]} #{corpus_keys[idx][1]}){tag} {corpus_texts[idx][:90]}")
    print("  After (Reranker top-3):")
    for rank, (j, idx) in enumerate(zip(r_order, r_top3), start=1):
        tag = " [GOLD]" if corpus_keys[idx] in gold else ""
        print(f"    {rank}. [{r_scores[j]:.3f}] ({corpus_keys[idx][0]} #{corpus_keys[idx][1]}){tag} {corpus_texts[idx][:90]}")

print(f"\nSaved top-{KEEP_TOP} reranked evidence for Step 6 -> {OUT_PATH}")