# step_3 run on keggel using gpu for bge-large-en-v1.5 model to generate embeddings and save to faiss index
import json
from pathlib import Path

import faiss
import numpy as np

DATA_DIR = Path(r"E:\ClaimVerify\data\processed")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
INDEX_PATH = DATA_DIR / "corpus.index"

assert CORPUS_PATH.exists(), f"Missing {CORPUS_PATH}"
assert INDEX_PATH.exists(), f"Missing {INDEX_PATH}"

# 1. Count lines in corpus.jsonl
line_count = 0
first_row = None
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        row = json.loads(line)
        if i == 0:
            first_row = row
        line_count += 1

print(f"corpus.jsonl lines: {line_count}")
print(f"Row 0 sample: {first_row}")

# 2. Load corpus.index and inspect metadata
size_bytes = INDEX_PATH.stat().st_size
size_mb = size_bytes / (1024 * 1024)
index = faiss.read_index(str(INDEX_PATH))
metric_name = "INNER_PRODUCT" if index.metric_type == faiss.METRIC_INNER_PRODUCT else str(index.metric_type)

print(f"corpus.index size: {size_bytes:,} bytes ({size_mb:.2f} MB)")
print(f"Index vectors (ntotal): {index.ntotal}")
print(f"Vector dim (d): {index.d}")
print(f"Index type: {type(index).__name__}, metric: {metric_name}")

# 3. Verify strict alignment and metric type
assert index.ntotal == line_count, (
    f"MISMATCH! index has {index.ntotal} vectors, corpus.jsonl has {line_count} lines"
)
assert index.d == 1024, f"Expected dim 1024, got {index.d}"
assert index.metric_type == faiss.METRIC_INNER_PRODUCT, "Expected IndexFlatIP (INNER_PRODUCT)"

# 4. Spot-check sample vectors for NaN/Inf and unit length (~1.0)
check_ids = [0, 1, line_count // 2, line_count - 1]
vecs = np.vstack([index.reconstruct(i) for i in check_ids])
assert not np.isnan(vecs).any(), "Found NaN values in index vectors!"
assert not np.isinf(vecs).any(), "Found Inf values in index vectors!"
norms = np.linalg.norm(vecs, axis=1)
print("Sample L2 norms (should be ~1.000):", np.round(norms, 4).tolist())

# 5. Self-retrieval check (vector 0 should match itself with score ~1.0)
q_vec = np.ascontiguousarray(vecs[0:1], dtype="float32")
scores, ids = index.search(q_vec, 3)
print("\nSelf-test (vector 0 top-3 matches):")
for s, idx in zip(scores[0], ids[0]):
    print(f"  score={s:.4f} | id={idx}")

assert ids[0][0] == 0 and np.isclose(scores[0][0], 1.0, atol=1e-3), (
    "Self-retrieval check failed!"
)
print("\nALL CHECKS PASSED: corpus.index is valid and aligned with corpus.jsonl.")