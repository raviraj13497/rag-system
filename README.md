# NASA Systems Engineering RAG QA System

## 1. Overview

This project is a local Retrieval-Augmented Generation (RAG) system designed to answer technical questions from the NASA Systems Engineering Handbook.

Traditional document QA systems fail on structured technical manuals where context spans multiple sections. This system solves that by preserving document hierarchy and using multi-hop retrieval to gather complete context before answering.

## 2. Architecture

The system follows a modular pipeline:

Ingestion → Indexing → Retrieval → API → UI
	•	Ingestion
Parses the PDF using PyMuPDF and extracts structured sections (chapter, section, subsection).
	•	Indexing
Converts chunks into embeddings using HuggingFace and stores them in a FAISS vector database with metadata.
	•	Retrieval
Uses similarity search + multi-hop retrieval based on parent_section to gather related context.
	•	API (FastAPI)
Exposes endpoints for querying the system.
	•	UI (Streamlit)
Provides a chat interface for users.

## 3. Key Design Decisions

Section-Based Chunking

Instead of splitting text randomly, chunks are created based on document structure. This preserves context and improves retrieval accuracy.

Multi-hop Retrieval

Answers in technical manuals often span multiple sections. The system retrieves related chunks using parent_section to build complete context.

Confidence Gating

The system avoids hallucination by rejecting low-confidence results before calling the LLM.

## 4. How to Run

**Backend:**
Deploy the backend isolated explicitly binding standard native port arrays natively safely handling background loads:
```bash
uvicorn app.main:app --reload
```
*Hosted natively at `http://localhost:8000`*

**Frontend:**
In a separate clean shell execution layer invoke the UI routing paths cleanly securely checking status explicitly natively:
```bash
streamlit run ui/app.py
```
*Interactive console inherently at `http://localhost:8501`*

## 5. Limitations
	•	PDF diagrams are not parsed
	•	Table structures may lose formatting
	•	Similarity threshold requires tuning


## 6. Future Improvements
	•	Better PDF parsing (tables + diagrams)
	•	Reranking models for improved retrieval
	•	Hybrid search (semantic + keyword)

## 7. Tech Stack
	•	Python
	•	FastAPI
	•	Streamlit
	•	LlamaIndex
	•	FAISS
	•	HuggingFace Embeddings

## 8. Summary

This system demonstrates how structured document understanding, combined with multi-hop retrieval and confidence gating, can significantly improve the reliability of RAG-based QA systems for technical documentation.