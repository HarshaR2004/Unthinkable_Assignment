import os
import json
import numpy as np
from tqdm import tqdm
import argparse
import re
from pathlib import Path
from typing import List
from sentence_transformers import SentenceTransformer
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
from PyPDF2 import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

# CONFIG
DOCS = [
    "Doc1.pdf",
    "Doc2.pdf"
]
OUT_FILENAME_DEFAULT = "docs_embeddings.json"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # smaller, good multilingual model
CHUNK_SIZE = 300  # words per chunk
CHUNK_OVERLAP = 50  # words overlap
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Search CONFIG
TOP_K = 3
ALPHA = 1.0  # Only use dense embeddings, no hybrid with BM25
MAX_SUMMARY_TOKENS = 200

# Load FLAN-T5 model for query answering
LLM_MODEL = "google/flan-t5-base"  # use a smaller LLM model
tokenizer = T5Tokenizer.from_pretrained(LLM_MODEL)
llm = T5ForConditionalGeneration.from_pretrained(LLM_MODEL).to(DEVICE)

# Load embedding model for document encoding
embedder = SentenceTransformer(EMBED_MODEL, device=DEVICE)

# Helper Functions
def extract_text_from_pdf(path: str) -> str:
    text = []
    try:
        with open(path, "rb") as f:
            reader = PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
    except Exception as e:
        print(f"Error reading PDF {path}: {e}")
    return "\n".join(text)

def read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading TXT {path}: {e}")
        return ""

def split_into_chunks(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i+chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks

def build_embeddings(chunks: List[str], model_name=EMBED_MODEL) -> np.ndarray:
    return embedder.encode(chunks, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

def load_embeddings(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [d['text'] for d in data]
    docs = [d['doc_name'] for d in data]
    embeddings = np.vstack([np.array(d['embedding'], dtype=float) for d in data])
    return {
        "entries": data,
        "texts": texts,
        "docs": docs,
        "embeddings": embeddings
    }

def normalize_scores(scores):
    min_s = np.min(scores)
    max_s = np.max(scores)
    if abs(max_s - min_s) < 1e-9:
        return np.zeros_like(scores)
    return (scores - min_s) / (max_s - min_s)

def cosine_search(index, query, top_k=TOP_K):
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    dense_scores = cosine_similarity([q_emb], index['embeddings'])[0]
    dense_norm = normalize_scores(dense_scores)
    top_idx = np.argsort(dense_norm)[::-1][:top_k]
    return top_idx, dense_norm[top_idx]

def synthesize_answer(retrieved_texts, question):
    context = "\n\n".join(retrieved_texts)
    prompt = (
        f"Extract the exact factual answer to the question below from the given context. "
        f"If the answer is clearly stated, repeat it exactly as written. "
        f"Do not add explanations or unrelated information.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEVICE)
    out = llm.generate(enc, max_new_tokens=MAX_SUMMARY_TOKENS, num_beams=4, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True)

def main():
    all_chunks = []
    meta = []

    # Process Documents
    print(f"Processing {len(DOCS)} files. Extracting and chunking...")
    for p in DOCS:
        print(f"Processing: {p}")
        text = extract_text_from_pdf(p)
        text = re.sub(r'\s+', ' ', text).strip()
        chunks = split_into_chunks(text)
        for i, c in enumerate(chunks):
            all_chunks.append(c)
            meta.append({
                "doc_name": Path(p).name,
                "chunk_id": i
            })

    if not all_chunks:
        print("No chunks extracted from documents.")
        return

    # Build embeddings
    print("Encoding chunks to embeddings...")
    dense_embeddings = build_embeddings(all_chunks)

    # Save everything to JSON
    out_data = []
    for i, m in enumerate(meta):
        out_data.append({
            "doc_name": m["doc_name"],
            "chunk_id": m["chunk_id"],
            "orig_text": all_chunks[i],
            "text": all_chunks[i],  # No translation, use original text
            "embedding": dense_embeddings[i].tolist()
        })

    with open(OUT_FILENAME_DEFAULT, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved {len(out_data)} chunks to {OUT_FILENAME_DEFAULT}")

    # Load embeddings for search
    print("Loading embeddings...")
    index = load_embeddings(OUT_FILENAME_DEFAULT)
    print(f"Loaded {len(index['entries'])} chunks from {OUT_FILENAME_DEFAULT}")

    # Run queries
    while True:
        q = input("\nEnter your question (or 'exit'): ").strip()
        if not q or q.lower() in ['exit', 'quit']:
            print("Goodbye.")
            break

        top_idx, scores = cosine_search(index, q)
        retrieved_texts = [index['texts'][i] for i in top_idx]
        retrieved_docs = [index['docs'][i] for i in top_idx]

        print("\nRetrieved (top chunks):")
        for rank, i in enumerate(top_idx, start=1):
            snippet = index['texts'][i][:400].replace("\n", " ").strip()
            print(f"[{rank}] doc: {index['docs'][i]}  chunk_id: {index['entries'][i].get('chunk_id','N/A')}")
            print(f"    {snippet} ...")

        print("\nSynthesizing answer (LLM)...")
        answer = synthesize_answer(retrieved_texts, q)
        print("\n===== ANSWER =====")
        print(answer)
        print("\nSources:")
        seen = set()
        for d in retrieved_docs:
            if d not in seen:
                print(" -", d)
                seen.add(d)

if _name_ == "_main_":
    main()