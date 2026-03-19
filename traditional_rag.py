"""
Traditional RAG — comparison baseline for PageIndex cookbooks
=============================================================
Uses the same documents and queries as the cookbook notebooks, but
retrieves via classic chunk-embed-search instead of PageIndex tree search.

Documents used in the cookbooks
--------------------------------
  vision_RAG_pageindex.ipynb   → "Attention Is All You Need" (1706.03762)
  pageindex_RAG_simple.ipynb   → arxiv 2501.12948

Models are served from Azure AI Foundry (credentials in .env).

Usage
-----
    python traditional_rag.py
    python traditional_rag.py --pdf path/to/your.pdf --query "Your question"
    python traditional_rag.py --chunk-size 512 --top-k 5
"""

import os
import argparse
import textwrap
import requests
import numpy as np
import pymupdf                          # PyMuPDF — already in requirements.txt
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Azure AI Foundry client
# ──────────────────────────────────────────────────────────────────────────────

def get_azure_client() -> AzureOpenAI:
    return AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
    )

EMBED_DEPLOYMENT = os.environ.get("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
CHAT_DEPLOYMENT  = os.environ.get("AZURE_CHAT_DEPLOYMENT",      "gpt-4.1")

# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — Document ingestion: extract text from PDF
# ──────────────────────────────────────────────────────────────────────────────

def download_pdf(url: str, dest: str) -> str:
    """Download *url* to *dest* if not already present. Returns dest path."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        print(f"Downloading {url} ...")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
        print(f"Saved to {dest}")
    else:
        print(f"Using cached PDF: {dest}")
    return dest


def extract_text_by_page(pdf_path: str) -> list[dict]:
    """Return a list of {'page': int, 'text': str} dicts — one per PDF page."""
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Chunking: split page text into overlapping fixed-size chunks
# ──────────────────────────────────────────────────────────────────────────────

def chunk_pages(
    pages: list[dict],
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[dict]:
    """
    Split the text of every page into word-based chunks.
    Each chunk carries the page number it came from.

    Args:
        pages:      output of extract_text_by_page()
        chunk_size: target chunk size in words
        overlap:    number of words shared between consecutive chunks
    """
    chunks = []
    for page in pages:
        words = page["text"].split()
        step = chunk_size - overlap
        for start in range(0, max(1, len(words) - overlap), step):
            chunk_words = words[start : start + chunk_size]
            if not chunk_words:
                continue
            chunks.append({
                "page":  page["page"],
                "text":  " ".join(chunk_words),
                "start": start,
            })
    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — Embedding: embed all chunks with Azure text-embedding model
# ──────────────────────────────────────────────────────────────────────────────

def embed_texts(client: AzureOpenAI, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of strings using the Azure embedding deployment.
    Returns a (N, D) float32 numpy array.
    """
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            input=batch,
            model=EMBED_DEPLOYMENT,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
    return np.array(all_embeddings, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Retrieval: cosine similarity search (no external vector DB)
# ──────────────────────────────────────────────────────────────────────────────

def cosine_similarity(query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
    """Return cosine similarity scores between query and every row in corpus."""
    q = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    c = corpus_vecs / (np.linalg.norm(corpus_vecs, axis=1, keepdims=True) + 1e-10)
    return c @ q


def retrieve(
    client: AzureOpenAI,
    query: str,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    top_k: int = 5,
) -> list[dict]:
    """Embed the query, rank chunks by cosine similarity, return top-k."""
    q_vec = embed_texts(client, [query])[0]
    scores = cosine_similarity(q_vec, chunk_embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]),
            "page":  chunks[idx]["page"],
            "text":  chunks[idx]["text"],
        })
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Answer generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_answer(client: AzureOpenAI, query: str, retrieved: list[dict]) -> str:
    """Generate a final answer from the retrieved chunks."""
    context = "\n\n---\n\n".join(
        f"[Page {r['page']}]\n{r['text']}" for r in retrieved
    )
    prompt = (
        "Answer the question based solely on the context below.\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        "Provide a clear, concise answer and mention which page(s) the information comes from."
    )
    response = client.chat.completions.create(
        model=CHAT_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def print_wrapped(text: str, width: int = 100) -> None:
    for line in text.splitlines():
        print(textwrap.fill(line, width=width) if line.strip() else "")


def print_separator(title: str = "") -> None:
    line = "─" * 80
    if title:
        pad = (78 - len(title)) // 2
        print(f"\n┌{line}┐")
        print(f"│{' ' * pad}{title}{' ' * (78 - pad - len(title))}│")
        print(f"└{line}┘")
    else:
        print(f"\n{line}")


# ──────────────────────────────────────────────────────────────────────────────
# Documents used in the cookbook (same as the notebooks)
# ──────────────────────────────────────────────────────────────────────────────

COOKBOOK_DOCS = {
    "attention": {
        "url":   "https://arxiv.org/pdf/1706.03762.pdf",
        "label": "Attention Is All You Need (vision_RAG_pageindex.ipynb)",
        "query": "What is the last operation in the Scaled Dot-Product Attention figure?",
    },
    "arxiv_2501": {
        "url":   "https://arxiv.org/pdf/2501.12948.pdf",
        "label": "arxiv 2501.12948 (pageindex_RAG_simple.ipynb)",
        "query": "What are the conclusions in this document?",
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_traditional_rag(
    pdf_path: str,
    query: str,
    chunk_size: int = 400,
    overlap: int = 80,
    top_k: int = 5,
) -> dict:
    """
    End-to-end traditional RAG pipeline.

    Returns a dict with keys: chunks_total, retrieved, answer.
    """
    client = get_azure_client()

    # 1. Extract
    print_separator("Step 1 — Extract text from PDF")
    pages = extract_text_by_page(pdf_path)
    print(f"Extracted text from {len(pages)} pages.")

    # 2. Chunk
    print_separator("Step 2 — Chunk")
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    print(f"Created {len(chunks)} chunks  (size={chunk_size} words, overlap={overlap} words).")

    # 3. Embed
    print_separator("Step 3 — Embed chunks")
    print(f"Embedding {len(chunks)} chunks with '{EMBED_DEPLOYMENT}' ...")
    chunk_texts = [c["text"] for c in chunks]
    chunk_embeddings = embed_texts(client, chunk_texts)
    print(f"Embedding matrix shape: {chunk_embeddings.shape}")

    # 4. Retrieve
    print_separator("Step 4 — Retrieve  (top-k cosine similarity)")
    print(f"Query: {query}\n")
    retrieved = retrieve(client, query, chunks, chunk_embeddings, top_k=top_k)
    for i, r in enumerate(retrieved, 1):
        print(f"  [{i}] score={r['score']:.4f}  page={r['page']}")
        print(f"       {r['text'][:120].strip()} ...")

    # 5. Generate
    print_separator("Step 5 — Generate answer")
    answer = generate_answer(client, query, retrieved)
    print_wrapped(answer)

    return {
        "chunks_total": len(chunks),
        "retrieved": retrieved,
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Traditional RAG baseline — compare with PageIndex cookbooks."
    )
    parser.add_argument(
        "--doc",
        choices=list(COOKBOOK_DOCS.keys()),
        default=None,
        help="Run against a cookbook document by key (attention | arxiv_2501). "
             "Ignored if --pdf is provided.",
    )
    parser.add_argument("--pdf",   default=None, help="Path to a local PDF file.")
    parser.add_argument("--url",   default=None, help="URL of a PDF to download.")
    parser.add_argument("--query", default=None, help="Question to answer.")
    parser.add_argument("--chunk-size", type=int, default=400, help="Words per chunk (default 400).")
    parser.add_argument("--overlap",    type=int, default=80,  help="Overlap in words (default 80).")
    parser.add_argument("--top-k",      type=int, default=5,   help="Chunks to retrieve (default 5).")
    parser.add_argument(
        "--all-docs",
        action="store_true",
        help="Run the pipeline on all cookbook documents.",
    )
    args = parser.parse_args()

    # ── resolve which docs to run ──────────────────────────────────────────
    if args.all_docs:
        docs_to_run = list(COOKBOOK_DOCS.values())
    elif args.pdf or args.url:
        if not args.query:
            parser.error("--query is required when using --pdf or --url.")
        pdf_path = args.pdf
        if args.url:
            fname = args.url.split("/")[-1]
            pdf_path = os.path.join("data", fname)
            download_pdf(args.url, pdf_path)
        docs_to_run = [{"url": None, "label": pdf_path, "query": args.query}]
        # store resolved path directly
        docs_to_run[0]["_resolved_path"] = pdf_path
    elif args.doc:
        entry = COOKBOOK_DOCS[args.doc].copy()
        if args.query:
            entry["query"] = args.query
        docs_to_run = [entry]
    else:
        # default: run the "Attention Is All You Need" doc
        docs_to_run = [COOKBOOK_DOCS["attention"].copy()]
        if args.query:
            docs_to_run[0]["query"] = args.query

    # ── run each doc ───────────────────────────────────────────────────────
    for entry in docs_to_run:
        print_separator(f"Document: {entry['label']}")

        # Resolve PDF path
        if "_resolved_path" in entry:
            pdf_path = entry["_resolved_path"]
        else:
            fname    = entry["url"].split("/")[-1]
            pdf_path = os.path.join("data", fname)
            download_pdf(entry["url"], pdf_path)

        result = run_traditional_rag(
            pdf_path=pdf_path,
            query=entry["query"],
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            top_k=args.top_k,
        )

        print_separator("Summary")
        print(f"  Total chunks indexed : {result['chunks_total']}")
        print(f"  Chunks retrieved     : {len(result['retrieved'])}")
        print(f"  Top chunk score      : {result['retrieved'][0]['score']:.4f}")
        print(f"  Top chunk page       : {result['retrieved'][0]['page']}")


if __name__ == "__main__":
    main()
