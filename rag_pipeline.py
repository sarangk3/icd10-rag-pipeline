"""
ICD-10 Medicare Guidelines — RAG Pipeline
==========================================
A retrieval-augmented generation (RAG) system for querying
CMS ICD-10-CM Official Coding Guidelines using:
  - Jina AI for embeddings (free tier)
  - ChromaDB for local vector storage
  - Anthropic Claude for answer generation

Author: Sarang
Built: June 2026
"""

# ============================================================
# CELL 1 — Install dependencies
# ============================================================
# Run this first in Google Colab or your terminal:
# !pip install anthropic chromadb pypdf requests


# ============================================================
# CELL 2 — Imports
# ============================================================

import anthropic
import chromadb
import requests
from pypdf import PdfReader

print("Libraries loaded.")


# ============================================================
# CELL 3 — Configuration
# ============================================================
# Get your free Jina key at: jina.ai
# Get your Anthropic key at: console.anthropic.com

JINA_API_KEY = "your-jina-api-key"
ANTHROPIC_API_KEY = "your-anthropic-api-key"

EMBEDDING_MODEL = "jina-embeddings-v3"
GENERATION_MODEL = "claude-sonnet-4-6"
CHUNK_SIZE = 600       # words per chunk
CHUNK_OVERLAP = 50     # words shared between adjacent chunks
TOP_K = 4              # number of chunks to retrieve per query
SCORE_THRESHOLD = None # set to e.g. 0.4 to filter low-relevance chunks

claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
print("Configuration set.")


# ============================================================
# CELL 4 — Parse PDF
# ============================================================
# In Google Colab: upload your PDF via the folder icon
# in the left sidebar, then update PDF_PATH below.

PDF_PATH = "ICD-10-CM Official Guidelines for Coding and Reporting.pdf"

def parse_pdf(path):
    """Extract raw text from a PDF file."""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

print(f"Parsing {PDF_PATH}...")
full_text = parse_pdf(PDF_PATH)
print(f"Done. {len(full_text):,} characters across {len(PdfReader(PDF_PATH).pages)} pages.")


# ============================================================
# CELL 5 — Chunk
# ============================================================
# Splits document into overlapping word-count windows.
# Overlap prevents information loss at chunk boundaries.

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into overlapping chunks by word count.
    
    chunk_size: number of words per chunk
    overlap: number of words shared between adjacent chunks
    
    Why overlap? A sentence split across two chunks would be
    lost without it. Overlap ensures boundary content appears
    in at least one chunk in full context.
    """
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

chunks = chunk_text(full_text)
print(f"Created {len(chunks)} chunks ({CHUNK_SIZE} words, {CHUNK_OVERLAP} overlap).")
print(f"\nChunk 1 preview:\n---\n{chunks[0][:400]}...")


# ============================================================
# CELL 6 — Embed
# ============================================================
# Converts each chunk from text into a 1024-dimensional vector.
# These vectors encode semantic meaning — similar meaning = nearby points.
# Uses Jina's retrieval.passage task (optimized for indexing documents).

def embed_texts(texts, api_key, batch_size=50):
    """
    Embed a list of texts using Jina AI embeddings API.
    
    Processes in batches to avoid API limits.
    Uses 'retrieval.passage' task for document chunks.
    Use 'retrieval.query' task for query embedding (see retrieve()).
    
    Returns: list of 1024-dimensional float vectors
    """
    all_embeddings = []
    url = "https://api.jina.ai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {
            "model": EMBEDDING_MODEL,
            "input": batch,
            "task": "retrieval.passage"
        }
        response = requests.post(url, headers=headers, json=payload)
        data = response.json()
        batch_embeddings = [item["embedding"] for item in data["data"]]
        all_embeddings.extend(batch_embeddings)
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks...")
    return all_embeddings

print("Embedding chunks with Jina...")
embeddings = embed_texts(chunks, JINA_API_KEY)
print(f"\nDone. Each chunk = {len(embeddings[0])} dimensions.")
print(f"First 10 numbers of embedding 1: {embeddings[0][:10]}")


# ============================================================
# CELL 7 — Index (store in ChromaDB)
# ============================================================
# ChromaDB is a local vector database — no cloud, no account.
# cosine similarity = standard for text (measures angle between vectors).
# 
# Key insight: indexing organizes vectors spatially so similarity
# search runs in O(log n) not O(n). Without an index, every query
# would compare against every chunk one by one.

def build_vector_store(chunks, embeddings, collection_name="icd10"):
    """
    Store chunks and their embeddings in a local ChromaDB collection.
    
    Uses cosine similarity (hnsw:space = cosine).
    Deletes and recreates collection on each run for a clean state.
    """
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    return collection

collection = build_vector_store(chunks, embeddings)
print(f"Stored {collection.count()} chunks in ChromaDB.")
print("Vector database ready.")


# ============================================================
# CELL 8 — Retrieve
# ============================================================
# Embeds the query using the same model (retrieval.query task),
# then finds the Top K most similar chunks by cosine distance.
#
# Deterministic: same question always returns same chunks.
# The LLM answer that follows is NOT deterministic (temperature).

def retrieve(question, top_k=TOP_K):
    """
    Find the most semantically relevant chunks for a question.
    
    Steps:
    1. Embed the question (retrieval.query task — optimized for queries)
    2. Search ChromaDB for nearest neighbors by cosine similarity
    3. Optionally filter by score threshold
    
    Returns: list of top_k chunk texts
    
    Key design decisions:
    - Pure vector search (no keyword/BM25 hybrid)
    - top_k controls retrieval/noise tradeoff
    - Score threshold (if set) drops low-confidence chunks
    """
    url = "https://api.jina.ai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": [question],
        "task": "retrieval.query"
    }
    response = requests.post(url, headers=headers, json=payload)
    query_embedding = response.json()["data"][0]["embedding"]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "distances"]
    )

    docs = results["documents"][0]
    distances = results["distances"][0]

    # Optional: filter by score threshold
    # ChromaDB returns cosine distance (lower = more similar)
    # Convert to similarity: similarity = 1 - distance
    if SCORE_THRESHOLD:
        filtered = [
            doc for doc, dist in zip(docs, distances)
            if (1 - dist) >= SCORE_THRESHOLD
        ]
        return filtered

    return docs

# Test retrieval
test_q = "what are Z codes"
retrieved = retrieve(test_q)
print(f'Retrieved {len(retrieved)} chunks for: "{test_q}"')
print("=" * 60)
for i, chunk in enumerate(retrieved):
    print(f"\n--- Chunk {i+1} ---\n{chunk[:300]}...")


# ============================================================
# CELL 9 — Generate (full RAG function)
# ============================================================
# Combines retrieval + Claude generation.
# The system prompt is the safety boundary — it defines what
# Claude is allowed to do and what it must refuse.
#
# Key lesson: removing grounding instructions turns a trustworthy
# clinical tool into a hallucination machine. The system prompt
# is a compliance artifact, not just a UX choice.

SYSTEM_PROMPT = """You are a Medicare coding assistant with expertise in ICD-10-CM.
Answer questions using ONLY the guideline excerpts provided in the context.
Always cite which excerpt you are drawing from (e.g. "Per Excerpt 2...").
If the answer is not in the provided context, say explicitly:
'This is not covered in the retrieved sections. Please refer to the full ICD-10-CM guidelines.'
Never guess or use outside knowledge."""

def ask(question):
    """
    Full RAG pipeline: retrieve relevant chunks, then generate answer with Claude.
    
    The LLM only sees the retrieved chunks — not the full document.
    This enables:
    - Citation and source attribution
    - Cost efficiency (pay per query, not per full document)
    - Grounding (answers are traceable to source text)
    """
    print(f'\nSearching for: "{question}"...')
    relevant_chunks = retrieve(question)

    # Build context block with labeled excerpts
    context = "\n\n---\n\n".join(
        [f"[Excerpt {i+1}]\n{chunk}" for i, chunk in enumerate(relevant_chunks)]
    )

    user_message = f"""Here are relevant excerpts from the ICD-10-CM Official Guidelines:

{context}

---

Based only on these excerpts, answer the following question:
{question}"""

    response = claude.messages.create(
        model=GENERATION_MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}]
    )

    answer = response.content[0].text

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(answer)
    print("\n" + "-" * 60)
    print("CHUNKS CLAUDE READ TO ANSWER THIS")
    print("-" * 60)
    for i, chunk in enumerate(relevant_chunks):
        print(f"\n[Excerpt {i+1}]: {chunk[:200]}...")

    return answer

print("RAG pipeline ready.")


# ============================================================
# CELL 10 — Ask a question the document can answer
# ============================================================

ask("What are Z codes and when should they be used?")


# ============================================================
# CELL 11 — Eval: ask something NOT in the document
# ============================================================
# A well-grounded RAG system says it doesn't know.
# A poorly grounded one hallucinates a confident wrong answer.
# This is your first eval.

ask("What is the reimbursement rate for CPT code 99213?")


# ============================================================
# CELL 12 — Experiment: change chunk size
# ============================================================
# The most important architectural parameter in RAG.
# Smaller = precise retrieval, less context per chunk
# Larger = more context, noisier retrieval
#
# To test: change CHUNK_SIZE at the top, re-run cells 5-8,
# ask the same question, compare answers.

# Try: CHUNK_SIZE = 200 (smaller, more chunks, more precise)
# Try: CHUNK_SIZE = 1200 (larger, fewer chunks, more context)
# Observe: does answer quality change? Does citation accuracy change?

print("Change CHUNK_SIZE in Cell 3 config and re-run cells 5-8 to experiment.")


# ============================================================
# CELL 13 — Stress test
# ============================================================

questions = [
    "What is the difference between a principal diagnosis and additional diagnosis?",
    "How should HCC codes be assigned for chronic conditions?",
    "What are the coding guidelines for diabetes with complications?",
    "When is it appropriate to use an unspecified code?",
]

for q in questions:
    print("\n" + "#" * 70)
    ask(q)
