"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 1000   # updated from 500 to 1000 characters for better context
CHUNK_OVERLAP     = 80    # characters

openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).
    """
    docs = []
    for file_path in sorted(corpus_dir.glob("*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            title = next((line.strip() for line in lines if line.strip()), file_path.stem)
            text = "".join(lines)
            
            docs.append({
                "source": file_path.name,
                "title": title,
                "text": text
            })
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into smaller chunks.

    Each chunk should be a dict with: source, title, section, text.

    Approach (your choice):
      - Simple: fixed-size windows (split text into N-character chunks with overlap)
      - Smarter: split on paragraph boundaries (\\n\\n), then pack paragraphs
        into chunks up to TARGET_CHUNK_SIZE characters

    The reference solution uses the smarter approach, plus heuristic
    section-header detection (short lines without terminal punctuation).
    Either approach is acceptable.

    """
    

    chunks: list[dict[str, Any]] = []
    section = "Introduction"      # text before the first header
    buffer = ""                   # chunk being built

    def save_chunk() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": buffer.strip(),
            })
        buffer = ""

    for para in chunk_by_paragraph(doc["text"]):
        if para == doc["title"]:
            continue                          

        if is_section_header(para):
            save_chunk()                      
            section = para
            continue

        pieces = chunk_by_sentence(para) if len(para) > TARGET_CHUNK_SIZE else [para]

        for piece in pieces:
            if buffer and len(buffer) + len(piece) + 1 > TARGET_CHUNK_SIZE:
                last_sentence = chunk_by_sentence(buffer)[-1]
                save_chunk()
                if len(last_sentence) <= CHUNK_OVERLAP:
                    buffer = last_sentence
            buffer = f"{buffer} {piece}".strip()

    save_chunk()                              
    return chunks

def chunk_by_sentence(text):
    """Split on sentence boundaries. Simpler than a proper NLP splitter."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]

def chunk_by_paragraph(text):
    """One chunk per paragraph."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def is_section_header(para: str) -> bool:
        # Headers in this corpus: short, one line, no ending punctuation.
        # e.g. "The Death of Julia Stoner"
        return len(para) < 80 and "\n" not in para and not para.endswith((".", "!", "?", '"', "'", ":"))

# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).

    """
    vectors: list[list[float]] = []
    batch_size = 100
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = openai.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in resp.data)
    return vectors


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection.

    """
    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert into Qdrant.
    Each chunk becomes one Qdrant point:
      - id: random UUID
      - vector: the embedding of the chunk's text
      - payload: the chunk dict itself (source, title, section, text)
    """
    
    texts = [f"{c['title']} — {c['section']}\n\n{c['text']}" for c in chunks]

    
    vectors = embed_texts(texts)

    
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, vectors)
    ]

    
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    print(f"  Upserted {len(points)} points into '{COLLECTION_NAME}'")


# ─── Stretch: BM25 index  ─────────────────────────────────────

_bm25 = None                       
_bm25_chunks: list[dict[str, Any]] = []   


def _tokenize(text: str) -> list[str]:
    """Lowercase and split into words. Same tokenizer for chunks AND queries."""
    return re.findall(r"\w+", text.lower())


def _build_bm25_index() -> None:
    """Load every chunk from Qdrant and build an in-memory BM25 index."""
    global _bm25, _bm25_chunks
    from rank_bm25 import BM25Okapi         

    points, _ = qdrant.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,                          # > 44 chunks, so one call gets all of them
        with_payload=True,
        with_vectors=False,
    )
    _bm25_chunks = [p.payload for p in points]
    corpus_tokens = [
        _tokenize(f"{c['title']} {c['section']} {c['text']}") for c in _bm25_chunks
    ]
    _bm25 = BM25Okapi(corpus_tokens)


def bm25_search(query: str, n: int = 20) -> list[dict[str, Any]]:
    """Return the top-n chunks by BM25 score, each with a 'bm25_score'."""
    if _bm25 is None:
        _build_bm25_index()
    scores = _bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [{**_bm25_chunks[i], "bm25_score": float(scores[i])} for i in top]

# ─── Stretch: Reciprocal Rank Fusion (Week 9-2) ─────────────────────────

RRF_K          = 60    
CANDIDATE_POOL = 20    


def _dense_retrieve(query: str, n: int) -> list[dict[str, Any]]:
    """Dense search only: the same logic as the original retrieve()."""
    query_vector = embed_texts([query])[0]
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=n,
        with_payload=True,
    ).points
    return [{**hit.payload, "dense_score": hit.score} for hit in hits]


def _chunk_key(chunk: dict[str, Any]) -> tuple[str, str, str]:
    """Identify the same chunk in both result lists."""
    return (chunk["source"], chunk["section"], chunk["text"])


def rrf_search(query: str, n: int = CANDIDATE_POOL) -> list[dict[str, Any]]:
    """Fuse dense and BM25 rankings with RRF; return the top-n fused chunks."""
    dense = _dense_retrieve(query, CANDIDATE_POOL)
    bm25 = [c for c in bm25_search(query, CANDIDATE_POOL) if c["bm25_score"] > 0]

    fused: dict[tuple[str, str, str], dict[str, Any]] = {}

    for name, results in (("dense", dense), ("bm25", bm25)):
        for rank, chunk in enumerate(results, start=1):
            key = _chunk_key(chunk)
            if key not in fused:
                fused[key] = {
                    "source": chunk["source"], "title": chunk["title"],
                    "section": chunk["section"], "text": chunk["text"],
                    "rrf_score": 0.0, "dense_rank": None, "bm25_rank": None,
                }
            fused[key]["rrf_score"] += 1.0 / (RRF_K + rank)
            fused[key][f"{name}_rank"] = rank

    ranked = sorted(fused.values(), key=lambda c: c["rrf_score"], reverse=True)
    return ranked[:n]

# ─── Stretch: cross-encoder reranker  ─────────────────────────

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"   
_reranker = None                                                


def _get_reranker():
    """Load the cross-encoder once, outside the query loop (Week 9-3)."""
    global _reranker
    if _reranker is None:
        import torch
        from sentence_transformers import CrossEncoder   
        _reranker = CrossEncoder(RERANKER_MODEL_NAME, device="cpu") # cpu for free tier, gpu if available

        with torch.no_grad():
            for p in _reranker.model.parameters():
                p.data = p.data.clone()
    return _reranker


def rerank(query: str, candidates: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Score each (query, chunk) pair jointly and return the top-k chunks."""
    if not candidates:
        return []

    # Same "story — section" context the embeddings got in ingest_chunks
    pairs = [
        (query, f"{c['title']} — {c['section']}\n\n{c['text']}") for c in candidates
    ]
    scores = _get_reranker().predict(pairs, batch_size=16, show_progress_bar=False)

    reranked = [
        {**c, "rerank_score": float(s), "rrf_rank": i}
        for i, (c, s) in enumerate(zip(candidates, scores), start=1)
    ]
    reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:k]

# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Hybrid + rerank retrieval (MP2 Step 6 stretch).

    1. Dense (Qdrant) top-20 and BM25 top-20 candidates
    2. Fuse both rankings with Reciprocal Rank Fusion
    3. Rerank the fused candidates with a cross-encoder, keep the top-k
    """
    candidates = rrf_search(query, n=CANDIDATE_POOL)
    top = rerank(query, candidates, k=k)
    # answer() reads c["score"] for citations: use the reranker's score
    return [{**c, "score": c["rerank_score"]} for c in top]


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer.

Rules:
1. Answer every part of the question. If it asks "who" and "where", give both.
2. Be specific: include the exact names, titles, places, numbers, objects and
   methods that appear in the excerpts. Do not replace them with vague words
   (write "Tottenham Court Road", not "a street").
3. Use the wording and spelling of the excerpts for key terms.
4. If the excerpts answer only part of the question, answer that part and say
   plainly which part the excerpts do not cover. Do not guess.
5. Cite the source (story title + section) for each claim."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result.

    TODO:
      - Call retrieve(question, k=k)
      - Format the retrieved chunks into a context string
        (include "[Source: <title> — <section>]" before each)
      - Call openai.chat.completions.create with SYSTEM_PROMPT and the user message
      - Return dict with: question, answer, citations, latency_ms
    """
    start = time.perf_counter()

    # 1. Retrieve the top-k chunks
    chunks = retrieve(question, k=k)

    # 2. Build the context: a source label in front of each chunk (Week 6 build_prompt)
    context = "\n\n".join(
        f"[Source: {c['title']} — {c['section']}]\n{c['text']}"
        for c in chunks
    )
    user_msg = f"Context:\n{context}\n\n---\n\nQuestion: {question}"

    # 3. Call the LLM (Week 6 ask_rag)
    resp = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
    )

    latency_ms = int((time.perf_counter() - start) * 1000)

    # 4. Citations: what the validator and the `ask` command read
    citations = [
        {
            "source":  c["source"],
            "title":   c["title"],
            "section": c["section"],
            "score":   round(c["score"], 3),
        }
        for c in chunks
    ]

    return {
        "question":   question,
        "answer":     resp.choices[0].message.content,
        "citations":  citations,
        "latency_ms": latency_ms,
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
