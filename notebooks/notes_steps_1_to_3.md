# ClaimVerify Final Notes: Step 1, Step 2 & Step 3

Simple, easy-to-understand notes covering everything we completed so far to prepare our evidence search engine.

---

## Quick Overview (Big Picture)

| Step | What We Did (1 Line) | Where It Ran | Output File | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | Collected the **14,533** Wikipedia pages referenced by FEVER | Laptop CPU | Page list (`train.jsonl`, `dev.jsonl`) | Done |
| **Step 2** | Extracted **all clean sentences** from those pages | Laptop CPU | `data/processed/corpus.jsonl` (**126,000** sentences) | Done |
| **Step 3** | Turned every sentence into **1,024-d vectors** and indexed them | Kaggle GPU | `data/processed/corpus.index` (**492.2 MB**) | Done & Saved Locally |

---

## Step 1 — Gather Wikipedia Pages (Laptop)
* **What:** Prepared FEVER `train.jsonl` and `dev.jsonl` and collected the **14,533** unique Wikipedia pages linked to those claims.
* **Why:** We need to know *which* Wikipedia articles to pull sentences from so we don't have to download all of Wikipedia.
* **Output:** Clean claim-evidence pairs (`train.jsonl`, `dev.jsonl`) and the page list for Step 2.

---

## Step 2 — Build Evidence Corpus (`src/step2_build_corpus.py`, Laptop CPU)
* **What:** Extracted **all clean, non-empty sentences** from those **14,533** Wikipedia pages—not just the proof sentences.
* **Format per line in `corpus.jsonl`:**
  ```json
  {"page_id": "Eiffel_Tower", "sent_id": 0, "text": "The Eiffel Tower is in Paris."}
  ```
* **Output:** `E:\ClaimVerify\data\processed\corpus.jsonl` — **126,000 sentences**.
* **Why:** Gives our search engine a real mini-Wikipedia to search through, including neighboring non-proof sentences.

---

## Step 3 — Embeddings & Search Index (Kaggle GPU → Saved Locally)
* **What:**
  1. Loaded all **126,000 sentences** from `corpus.jsonl`.
  2. Passed every sentence through **`BAAI/bge-large-en-v1.5`** (~1.34 GB) to turn its *meaning* into **1,024 normalized numbers** (length = `1`).
  3. Stored all 126,000 vectors in a **FAISS `IndexFlatIP`** index.
* **Run stats:** 1 × Tesla T4 GPU, `batch_size=64`, **`1,969/1,969` batches** in **20 min 22 sec** (`9.12 it/s`).
* **Output:** `E:\ClaimVerify\data\processed\corpus.index` — **492.2 MB** (`126,000 × 1,024` `float32` vectors).
* **Sanity check query:** *"The Eiffel Tower is in France."*
  * **#1 (`0.731`):** *"The monument held this designation until 1889 , when the Eiffel Tower was completed in Paris , France ."*
  * **#2 (`0.684`):** *"The headquarters of the Council of Europe are in Strasbourg , France ."*
  * **#3 (`0.676`):** *"France has long been a global centre of art , science , and philosophy ."*
* **Cleanup:** Downloaded `corpus.index` locally, deleted duplicate copies, and cleared Kaggle workspace resources to protect free GPU quota.

---

## 4 Simple Rules Not to Mix Up
1. **Text vs. Numbers:** `corpus.index` holds **only vectors (numbers)**, not Wikipedia text. The actual sentences stay in `corpus.jsonl`.
2. **Row Alignment:** **Line `0`** of `corpus.jsonl` matches **Vector `0`** of `corpus.index`. Never reorder `corpus.jsonl`.
3. **Cosine Similarity Happens in Step 4:** Step 3 only *prepared* the normalized vectors (so Inner Product = cosine similarity). Real claim search runs in **Step 4**.
4. **Git & Slides:** Keep `corpus.jsonl` and `corpus.index` inside `E:\ClaimVerify\data\processed\` (ignored by Git). *(Note: Original ClaimGuard slides had 12,549 pages → 109,350 sentences; this rebuild has 14,533 pages → 126,000 sentences.)*

---

## Next Step
* **Step 4 (Local Check & Retrieval):** Verify `corpus.index` loads cleanly on your laptop CPU, confirm `index.ntotal == 126000`, and start running real claim searches.