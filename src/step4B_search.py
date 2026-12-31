import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(r"E:\ClaimVerify\data\processed")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
INDEX_PATH = DATA_DIR / "corpus.index"
TOP_K = 20

# 1. Load all Wikipedia sentences (line 0 matches vector 0)
print("Loading corpus.jsonl...")
corpus = []
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        corpus.append(json.loads(line))
print(f"Loaded {len(corpus):,} sentences")

# 2. Load the saved FAISS index
print("Loading corpus.index...")
index = faiss.read_index(str(INDEX_PATH))
assert index.ntotal == len(corpus), "Row mismatch between corpus.jsonl and corpus.index!"
print(f"Loaded {index.ntotal:,} vectors (dim={index.d})")

# 3. Load the same embedding model used in Step 3
print("Loading BAAI/bge-large-en-v1.5 on CPU...")
model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
print("Ready!\n")


def search_claim(claim: str, top_k: int = TOP_K, show_top: int = 5):
    t0 = time.perf_counter()

    # Turn the claim into 1,024 normalized numbers
    q_vec = model.encode(
        [claim],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    q_vec = np.ascontiguousarray(q_vec, dtype="float32")

    # Cosine similarity search across all 126,000 vectors
    scores, ids = index.search(q_vec, top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"\nClaim: {claim}")
    print(f"Retrieved top-{top_k} in {elapsed_ms:.0f} ms (showing top-{show_top}):")
    for rank, (score, idx) in enumerate(zip(scores[0][:show_top], ids[0][:show_top]), start=1):
        row = corpus[idx]
        print(f"  {rank}. [{score:.3f}] ({row['page_id']} #{row['sent_id']}) {row['text']}")


# Two quick test claims
search_claim("The Eiffel Tower is in France.")
search_claim("19 Kids and Counting was cancelled in 2015.")

# Test your own claims without reloading the model
while True:
    user_claim = input("\nType a claim to test (or 'q' to quit): ").strip()
    if not user_claim or user_claim.lower() == "q":
        break
    search_claim(user_claim)