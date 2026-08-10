# DocuMind — Intelligent PDF Question Answering

**DocuMind** is an AI-powered **Retrieval-Augmented Generation (RAG)** chatbot that allows users to upload PDF documents and ask questions about their content in natural language.

Instead of manually searching through lengthy documents, DocuMind retrieves the most relevant information and generates **context-aware answers grounded in the uploaded documents**.

## Features

* Upload and process PDF documents
* Intelligent document retrieval
* Natural-language question answering
* Context-aware responses using RAG
* Source-aware answers
* Clean, modern chatbot interface

## Tech Stack

**Python · Streamlit · LangChain · Gemini · PyMuPDF · Vector Search**

## How It Works

```text
PDF Upload
    ↓
Text Extraction
    ↓
Document Chunking
    ↓
Embeddings & Vector Store
    ↓
Relevant Context Retrieval
    ↓
LLM Response Generation
    ↓
Answer
```
# NOTE:
Create a `.env` file and add your API credentials before running the application.

## Project Goal

DocuMind demonstrates how **RAG can transform unstructured documents into an interactive knowledge assistant**, making document-based information faster and easier to access.

---

