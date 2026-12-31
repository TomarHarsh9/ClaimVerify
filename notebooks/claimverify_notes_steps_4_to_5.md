# ClaimVerify Notes: Step 4 & Step 5

Simple notes for everything done **after Step 3** (`src/step3_build_faiss_index.py`, reconstructed after the original Kaggle notebook was deleted): checking the index, running FAISS search tests, and reranking the top-20 matches down to top-5 on Laptop CPU and Kaggle GPU.

---

## Quick Overview

| Step | Script / Where | What We Did (1 Line) | Output File | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Step 4A** | `src/step4A_verify_index.py` (Laptop CPU) | Safety check proving `corpus.index` and `corpus.jsonl` are not broken or misaligned | None (check only) | Done |
| **Step 4B** | `src/step4B_search.py` (Laptop CPU) | Quick test searching example claims by hand (`top-20`) | None (test only) | Done |
| **Step 4C** | `src/step4C_recall.py` (Laptop CPU) | Practice exam for FAISS-only on **200** `dev.jsonl` claims (`29.0 s`) | `data/processed/step4b_candidates.jsonl` *(legacy filename kept so downstream scripts match)* | Done |
| **Step 5A** | `src/step5_rerank.py` (Laptop CPU) | Reranked top-20 → top-5 on the first **50** claims (`474.7 s`) | `data/processed/step5_reranked.jsonl` | Done |
| **Step 5B** | Kaggle Notebook (`GPU T4 x2`) | Same `step5_rerank.py` logic on all **200** claims (`11.7 s`), checked first 50 | `data/processed/step5_reranked_200.jsonl` | Done & saved locally |

---

## Step 4A — Index Safety Check

* **Why we did it:** `corpus.index` stores **only numbers**, not text. If even 1 row were missing or shifted after downloading, every search would silently return the **wrong Wikipedia sentence**.
* **What we checked:**
  * Both `corpus.jsonl` and `corpus.index` have **126,000** rows, and the index is **492.2 MiB / 516.1 MB** (`516,096,045` bytes).
  * Every vector has **1,024** numbers, length **`1.0`**, no broken `NaN`/`Inf` values, and uses `IndexFlatIP` (`INNER_PRODUCT`) so scores act as cosine similarity.
  * Self-test: searching vector `0` matched itself (`id=0`) at rank `#1` with score `1.0000`.

---

## Step 4B — Quick Hand Test

* **What we did:** Loaded `BAAI/bge-large-en-v1.5` (1.34 GB) on CPU, typed test claims, and pulled the **top-20** closest sentences (warm-up ~`5.7 s`, next claim ~`1.25 s`).
* **Example:** An Eiffel Tower test claim returned `Washington_Monument #13` at `#1` (`0.731`). *(Note: exact query wording and whether the Eiffel Tower page is present inside the 126,000-sentence `corpus.jsonl` subset are not yet verified here—if that page is missing from the subset, FAISS falls back to the closest landmark sentence.)*
* **Why it wasn't enough:** It only proved search **turns on** — not how often it finds the right proof sentence.

---

## Step 4C — Practice Exam for FAISS (`n = 200`)

* **What `dev.jsonl` is:** **FEVER's official held-out dev set** — kept strictly separate from Step 6's `verifier_train.jsonl` and `verifier_dev.jsonl` (not training data, and not a blind final test).
  * Total rows: **19,998** (`13,332` usable `SUPPORTS`/`REFUTES` claims; `6,666` `NOT ENOUGH INFO`/empty rows skipped).
  * Coverage check: all **13,332 / 13,332** usable claims have at least one real proof sentence inside `corpus.jsonl`.
* **What "Recall@K" means:** Out of 200 test claims, **how many times** did **at least 1** real proof sentence (`≥ 1` match) show up inside the **top-K** results?
* **Result (200 claims, `seed=42`, `29.0 s` on CPU):**

| List size checked | Claims with proof inside | FAISS-only score |
| :--- | :---: | :---: |
| **Top 1** (Recall@1) | `115 / 200` | **57.5%** |
| **Top 5** (Recall@5) | `161 / 200` | **80.5%** |
| **Top 10** (Recall@10) | `170 / 200` | **85.0%** |
| **Top 20** (Recall@20) | `179 / 200` | **89.5%** |

* **Why we saved `step4b_candidates.jsonl`:** It stores the exact **top-20** FAISS matches per claim so Step 5 can reuse them directly without re-running FAISS.
* **Hard limit:** FAISS completely missed the proof sentence on **21 / 200 claims (10.5%)** at top-20.

---

## Step 5 — Reranker (Top-20 → Top-5)

* **Model used:** `BAAI/bge-reranker-large` (**2.24 GB**, `393/393` weights, `max_length=512`).
* **Why we need it (FAISS vs. Reranker):**
  * **FAISS (bi-encoder):** Reads the claim and each sentence **separately** — super fast for 126,000 sentences, but misses subtle clues.
  * **Reranker (cross-encoder):** Reads the claim and candidate sentence **side by side** — slower, so it ignores the other 125,980 sentences and checks **only** the 20 candidates FAISS gave it.
* **Fixed ClaimVerify rule:** In this project, the reranker **always runs on FAISS's top-20 candidates** (`step4b_candidates.jsonl`), reorders `#1` to `#20`, checks Recall@1 / @5 / @10 / @20 *before* cutting off `#6–#20`, and saves the **top-5** plain-text sentences.

### 5A — Laptop CPU Test (`n = 50`)

* **Output:** `data/processed/step5_reranked.jsonl` (**474.7 s** ≈ 7 min 55 sec for `50 × 20 = 1,000` pairs).

| Metric | FAISS-only (`n = 50`) | + Reranker (`n = 50`) | Change |
| :--- | :---: | :---: | :---: |
| **Recall@1** | `68.0%` (`34/50`) | `64.0%` (`32/50`) | **−4.0 pp** (−2 claims) |
| **Recall@5** | `86.0%` (`43/50`) | `80.0%` (`40/50`) | **−6.0 pp** (−3 claims) |
| **Recall@10** | `88.0%` (`44/50`) | `90.0%` (`45/50`) | **+2.0 pp** (+1 claim) |
| **Recall@20** | `90.0%` (`45/50`) | `90.0%` (`45/50`) | **0.0 pp** (no change) |

* **Real example of why Recall@1 slipped:**
  * *Claim:* "As of 2014, the electric chair is an optional form of execution in Alabama, Florida, South Carolina, and Idaho."
  * *Gold sentence:* `Electric_chair #13`
  * *FAISS placed it:* **#1** (`0.933`)
  * *Reranker placed it:* **#3** (`0.923`), behind neighboring lines `#14` (`0.953`, *"They allow the prisoner..."*) and `#12` (`0.948`, *"Although some states still maintain..."*).
* **Why Recall@5 dropped here (not a code bug):**
  * Only **50 claims** means **1 claim = 2 pp**, so just **3 claims** slipping out of top-5 caused the whole `−6.0 pp` drop.
  * FAISS already had `43/50` (`86.0%`) inside top-5, leaving only **2 claims** with gold evidence in `#6–#20` to pull up — lots of room to lose, very little room to gain.

### 5B — Kaggle GPU Run (`n = 200`)

* **Setup:** Ran the same `step5_rerank.py` logic on Kaggle `GPU T4 x2` (`cuda:0`), `sentence-transformers 5.7.0`, FP16 autocast, `BATCH_SIZE = 32` (`125` batches).
* **Files uploaded:** Only `corpus.jsonl` and `step4b_candidates.jsonl` (no `corpus.index` needed).
* **Speed:** Scored **4,000 pairs** (`200 × 20`) in **11.7 s** — roughly **162× faster per pair** than laptop CPU.
* **Cross-check passed:** First-50 Recall@K matched Laptop CPU results; `FAISS-only` on `n = 200` matched Step 4C identically. *(Note: raw FP16 GPU logits vs. FP32 CPU logits can show minor floating-point differences.)*
* **Saved locally:** `data/processed/step5_reranked_200.jsonl`.

| Metric | FAISS-only (`n = 200`) | + Reranker (`n = 200`) | Net Change |
| :--- | :---: | :---: | :---: |
| **Recall@1** | `57.5%` (`115/200`) | `56.5%` (`113/200`) | **−1.0 pp** (−2 claims) |
| **Recall@5** | `80.5%` (`161/200`) | `81.5%` (`163/200`) | **+1.0 pp** (+2 claims) |
| **Recall@10** | `85.0%` (`170/200`) | `87.0%` (`174/200`) | **+2.0 pp** (+4 claims) |
| **Recall@20** | `89.5%` (`179/200`) | `89.5%` (`179/200`) | **0.0 pp** (no change) |

* **Why Recall@5 flipped from negative to positive:**
  * Claims `1–50`: `43/50 → 40/50` (**−3 claims**)
  * Claims `51–200`: `118/150` (`78.7%`) → `123/150` (`82.0%`) (**+5 claims**)
  * Total (`1–200`): `161/200 → 163/200` (**+2 claims**, `+1.0 pp`)

---

## Original ClaimGuard Slides vs. ClaimVerify (Completed Steps Only)

| Metric | ClaimVerify (`n = 200`, `126,000` sentences) | Original ClaimGuard (`n = 2,000`, `109,350` sentences) |
| :--- | :---: | :---: |
| **Recall@1** | `57.5% → 56.5%` (**−1.0 pp**) | `28.0% → 24.5%` (**−3.5 pp**) |
| **Recall@5** | `80.5% → 81.5%` (**+1.0 pp**) | `56.9% → 59.1%` (**+2.2 pp**) |
| **Recall@10** | `85.0% → 87.0%` (**+2.0 pp**) | `66.2% → 70.1%` (**+3.9 pp**) |
| **Recall@20** | `89.5% → 89.5%` (**0.0 pp**) | `73.3% → 73.3%` (**0.0 pp**) |

Both show the **exact same direction**: small dip at `@1`, gain at `@5` and `@10`, flat at `@20`. *(Raw numbers are not directly comparable: a larger corpus typically adds distractors rather than boosting recall unless it fills missing gold pages. The most likely driver behind ClaimVerify's higher Recall@20 (`89.5%` vs. `73.3%`) is verified **100% gold-sentence coverage**—along with the smaller `n = 200` sample and the `≥ 1` hit rule—since the original ClaimGuard material does not report its gold-coverage rate or exact hit rule.)*

---

## 5 Quick Rules to Remember

* **Recall@20 never changes during reranking:** Reranking only shuffles the 20 sentences FAISS found — it cannot rescue the **21 / 200** missed claims.
* **Fixed top-20 rule in ClaimVerify:** Here, the reranker always reads FAISS's **top-20** and keeps the **top-5** (to try top-50, you'd have to re-run `step4C_recall.py` first).
* **Why `@10` and `@20` print even though we keep top-5:** The code checks the full reordered 20-item list *before* throwing away `#6–#20`.
* **Small samples are noisy:** On `n = 50`, 3 claims = `6.0 pp`. Even on `n = 200`, `+1.0 pp` at `@5` is only **2 claims** — so running `n = 2,000` on Kaggle later gives a much firmer test.
* **Where `step5_reranked_200.jsonl` is stored:** Saved inside `data/processed/` on your laptop with the **top-5 plain-text sentences** ready for the next stage.