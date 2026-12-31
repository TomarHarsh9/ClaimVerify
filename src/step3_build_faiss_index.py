"""
Step 3: Build FAISS Dense Retrieval Index (ClaimVerify)
NOTE: Reconstructed reproducible script — the original executed Kaggle GPU notebook
i do not run this step on my laptop"""

import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# CONFIG
MODEL_NAME = "BAAI/bge-large-en-v1.5"
CHUNK_SIZE = 10000          # Encodes in chunks to keep RAM usage low
BATCH_SIZE = 128            # Safe on Kaggle T4 (use 32 if running on CPU)

IS_KAGGLE = Path("/kaggle/input").exists()
if IS_KAGGLE:
    CORPUS_PATH = next(Path("/kaggle/input").rglob("corpus.jsonl"), None)
    assert CORPUS_PATH is not None, "corpus.jsonl not found in /kaggle/input!"
    OUT_INDEX = Path("/kaggle/working/corpus.index")
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
    OUT_INDEX = PROJECT_ROOT / "data" / "processed" / "corpus.index"
    OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)


def load_corpus_texts(path: Path) -> list[str]:
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                texts.append(str(row["text"]))
    return texts


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Mode: {'Kaggle' if IS_KAGGLE else 'Local'} | Device: {device}")
    print(f"Loading corpus from: {CORPUS_PATH}")

    texts = load_corpus_texts(CORPUS_PATH)
    print(f"Loaded {len(texts):,} sentences")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)

    # Normalized embeddings + IndexFlatIP => exact cosine similarity
    dim = model.get_sentence_embedding_dimension()
    index = faiss.IndexFlatIP(dim)
    print(f"Embedding dimension: {dim} | Building FAISS IndexFlatIP...")

    bs = BATCH_SIZE if device == "cuda" else 32
    for start in range(0, len(texts), CHUNK_SIZE):
        chunk = texts[start : start + CHUNK_SIZE]
        emb = model.encode(
            chunk,
            batch_size=bs,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        index.add(emb.astype(np.float32))
        print(f"Indexed {index.ntotal:,} / {len(texts):,} sentences")

    assert index.ntotal == len(texts), "Index count does not match corpus.jsonl!"
    faiss.write_index(index, str(OUT_INDEX))

    elapsed_min = (time.perf_counter() - t0) / 60.0
    size_mb = OUT_INDEX.stat().st_size / (1024 * 1024)
    print(f"\nSaved FAISS index -> {OUT_INDEX}")
    print(f"Vectors: {index.ntotal:,} | Dim: {index.d} | Size: {size_mb:.1f} MiB | Elapsed: {elapsed_min:.2f} min")


if __name__ == "__main__":
    main()