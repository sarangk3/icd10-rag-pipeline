# ICD-10 Medicare Guidelines — RAG Pipeline

A retrieval-augmented generation (RAG) system for querying the CMS ICD-10-CM Official Coding Guidelines using natural language questions.

Built as a learning project to understand RAG architecture from first principles — parsing, chunking, embedding, indexing, retrieval, and grounded generation.

---

## What it does

Upload the ICD-10-CM Official Guidelines PDF and ask clinical coding questions in plain English. The system retrieves the most relevant sections and generates cited answers using Claude.

**Example queries:**
- "What are Z codes and when should they be used?"
- "What are the coding guidelines for diabetes with complications?"
- "When is it appropriate to use an unspecified code?"

The system correctly refuses to answer questions outside the document scope (e.g. CPT reimbursement rates) rather than hallucinating.

---

## Stack

| Component | Tool | Purpose |
|---|---|---|
| PDF parsing | pypdf | Extract raw text from CMS guidelines |
| Chunking | Custom (word-count + overlap) | Split into searchable pieces |
| Embeddings | Jina AI jina-embeddings-v3 | Convert text to 1024-dimensional vectors |
| Vector store | ChromaDB (local) | Store and search embeddings |
| Generation | Anthropic Claude Sonnet | Answer questions from retrieved chunks |

---

## Architecture

```
PDF → Parse → Chunk → Embed → ChromaDB
                                  ↓
Question → Embed → Similarity Search → Top K Chunks → Claude → Answer + Citations
```

### Key design decisions

**Pure vector search (no hybrid)**
Semantic-only retrieval outperforms hybrid search on this document because ICD-10 terminology is consistent enough that keyword matching introduces noise rather than signal.

**600-word chunks with 50-word overlap**
Overlap prevents information loss at chunk boundaries. Sentences that straddle two chunks appear in full context in at least one of them.

**Grounded system prompt**
Claude is instructed to answer only from retrieved excerpts and to explicitly refuse out-of-scope questions. The system prompt is a compliance artifact — removing it converts a trustworthy clinical tool into a hallucination risk.

**Score threshold optional**
SCORE_THRESHOLD can be set to filter low-confidence chunks. Useful when returning no answer is preferable to returning an uncertain one — appropriate for clinical decision support contexts.

---

## Setup

**1. Install dependencies**
```bash
pip install anthropic chromadb pypdf requests
```

**2. Get API keys**
- Jina AI: [jina.ai](https://jina.ai) — free tier, no credit card required
- Anthropic: [console.anthropic.com](https://console.anthropic.com)

**3. Get the document**
Download the ICD-10-CM Official Guidelines for Coding and Reporting from [cms.gov](https://www.cms.gov/medicare/coding-billing/icd-10-codes).

**4. Configure**
Update the configuration block in Cell 3:
```python
JINA_API_KEY = "your-jina-key"
ANTHROPIC_API_KEY = "your-anthropic-key"
PDF_PATH = "path/to/your/ICD-10-CM-Guidelines.pdf"
```

**5. Run**
In Google Colab or locally, run cells top to bottom.

---

## What I learned building this

**Retrieval is the ceiling on answer quality.** No matter how capable the LLM, it cannot answer correctly from wrong chunks. Most RAG engineering effort belongs on retrieval quality, not prompt tuning.

**Embedding is not reading.** Embedding models convert text to geometric coordinates encoding meaning. They don't reason — they measure. Jina v3 produces 1024-dimensional vectors where cosine distance between points corresponds to semantic similarity.

**The system prompt is a safety boundary, not decoration.** Tested by asking a question outside the document scope (CPT reimbursement rates). With grounding instructions: correct refusal. Without: confident hallucination.

**Chunk size is the most important architectural parameter.** Smaller chunks improve retrieval precision but reduce context per chunk. Larger chunks provide more context but introduce retrieval noise. The right value is domain-specific and should be measured, not assumed.

**Hybrid search can hurt as well as help.** Dify's hybrid search (semantic + keyword) returned the document title page above actual Z codes content because the title keyword-matched the query. Pure vector search retrieved the correct content first.

---

## Experiments to try

1. **Change chunk size** — set `CHUNK_SIZE` to 200 or 1200, re-index, ask the same question, compare answers
2. **Add score threshold** — set `SCORE_THRESHOLD = 0.4`, observe when the system returns nothing vs a low-confidence answer
3. **Remove grounding** — delete the refusal instruction from `SYSTEM_PROMPT`, re-ask the CPT question, observe hallucination
4. **Add a second document** — ingest the CMS Chronic Care Management billing guide alongside the ICD-10 guidelines, observe cross-document retrieval

---

## Context

Built as part of learning the AI solutions architect skill set — specifically understanding how production RAG systems work at the component level before working with higher-level abstractions.

Related reading:
- *AI Engineering* by Chip Huyen
- Hamel Husain's evals writing at hamel.dev
- Anthropic's Building Effective Agents guide
