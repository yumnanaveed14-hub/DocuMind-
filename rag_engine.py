"""
rag_engine.py — Core RAG Pipeline (Groq )

Uses:
  - sentence-transformers  : FREE local embeddings 
  - FAISS                  : FREE local vector search
  - Groq API               : FREE LLM (LLaMA 3)
  - PyMuPDF                : FREE PDF text extraction

  Yumna Naveed
  Yusra Isar
  Reyan Afzal

"""

import re
import os
import numpy as np
import faiss
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Load the embedding model once 
print("Loading embedding model...")
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready!")



# TEXT SPLITTER


def split_into_chunks(text, chunk_size=200, overlap=40):
    """
    Split text into overlapping word-based chunks.
    
    WHY CHUNKS?   LLMs cannot read thousands of words at once.
    WHY OVERLAP?  Prevents sentences at chunk boundaries from being cut in half.
    """
    text  = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks



# RAG ENGINE CLASS


class RAGEngine:
    """
    Embeddings  - sentence-transformers (local, free)
    Vector DB   - FAISS (local, free)
    LLM         - Groq LLaMA 3 (free API)
    """

    LLM_MODEL = "llama-3.1-8b-instant"   

    def __init__(self, chunk_size=200, top_k=3):
        self.client     = Groq(api_key=GROQ_API_KEY)
        self.chunk_size = chunk_size
        self.top_k      = top_k
        self.chunks     = []
        self.index      = None
        self.num_chunks = 0

    def build_index(self, text):
        """Split text - embed with local model - build FAISS index."""
        # Step 1: Split
        self.chunks     = split_into_chunks(text, self.chunk_size)
        self.num_chunks = len(self.chunks)

        # Step 2: Embed locally 
        vectors = EMBEDDER.encode(
            self.chunks,
            show_progress_bar  = False,
            convert_to_numpy   = True,
            normalize_embeddings = True,  # normalize for cosine similarity
        ).astype("float32")

        # Step 3: Build FAISS index
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return self.num_chunks

    def retrieve(self, question):
        """Embed question locally → find top_k most similar chunks."""
        q_vec = EMBEDDER.encode(
            [question],
            convert_to_numpy     = True,
            normalize_embeddings = True,
        ).astype("float32")

        _, indices = self.index.search(q_vec, self.top_k)
        return [self.chunks[i] for i in indices[0] if i < len(self.chunks)]

    def ask(self, question, chat_history=None):
        """Full RAG: retrieve → generate. Returns (answer, sources)."""
        if chat_history is None:
            chat_history = []

        sources = self.retrieve(question)
        context = "\n\n---\n\n".join(sources)

        system = (
            "You are a helpful assistant. Answer questions using ONLY the "
            "CONTEXT from the uploaded PDF document below.\n\n"
            "RULES:\n"
            "1. Use ONLY the CONTEXT. No outside knowledge.\n"
            "2. If the answer is not in the CONTEXT, say: "
            "'I could not find that information in the uploaded document.'\n"
            "3. Be clear and structured. Use bullet points for lists.\n"
            "4. Never make up information.\n\n"
            f"CONTEXT:\n{context}"
        )

        messages = [{"role": "system", "content": system}]
        for msg in chat_history[-6:]:
            if msg["role"] in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": question})

        resp = self.client.chat.completions.create(
            model       = self.LLM_MODEL,
            messages    = messages,
            temperature = 0.2,
            max_tokens  = 700,
        )
        return resp.choices[0].message.content.strip(), sources
