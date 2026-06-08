"""
Drug Discovery RAG Pipeline
============================
Author  : Shaik Shireen
Project : RAG-based Q&A system for drug discovery research literature
GitHub  : github.com/shaikshireen01-MS/drug-discovery-rag

Description
-----------
A Retrieval-Augmented Generation (RAG) pipeline that answers natural-language
questions about drug discovery, molecular ML, and antiviral research using a
curated knowledge base of the author's published papers, patents, and domain
literature.

Architecture:
  1. KNOWLEDGE BASE  — JSON chunks of research papers + domain literature
  2. EMBEDDING       — TF-IDF + keyword overlap (no external embedding API needed)
  3. RETRIEVAL       — Cosine similarity to find top-k relevant chunks
  4. GENERATION      — Anthropic Claude API (claude-sonnet-4-20250514) answers
                       conditioned on retrieved context
  5. EVALUATION      — Source attribution + confidence scoring

Requirements:
  pip install anthropic scikit-learn numpy

Usage:
  python rag_pipeline.py
  python rag_pipeline.py --query "How does Bayesian uncertainty quantification help in drug screening?"
  python rag_pipeline.py --interactive
"""

import os
import json
import argparse
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import anthropic

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "data" / "knowledge_base.json"
TOP_K              = 3        # Number of chunks to retrieve
MAX_TOKENS         = 800      # Max tokens for Claude response
MODEL              = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are a specialized scientific assistant for drug discovery and molecular machine learning research.

You answer questions ONLY using the provided research context below. Your responses should:
- Be scientifically precise and cite the source paper/patent when referencing specific findings
- Highlight quantitative results (R², MAE, AUC improvements) when relevant
- Connect retrieved information to broader drug discovery concepts
- Acknowledge when the retrieved context does not fully answer the question

Always end your response with a one-line "Source:" attribution listing which papers informed your answer.
"""


# ─────────────────────────────────────────────────────────────────────────────
# 1. KNOWLEDGE BASE LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_knowledge_base(path: Path) -> list[dict]:
    """Load and validate the JSON knowledge base."""
    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)
    print(f"[KB] Loaded {len(docs)} document chunks from knowledge base.")
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# 2. RETRIEVER  (TF-IDF Cosine Similarity)
# ─────────────────────────────────────────────────────────────────────────────

class TFIDFRetriever:
    """
    Lightweight retriever using TF-IDF embeddings and cosine similarity.
    For production use, replace with sentence-transformers or OpenAI embeddings.
    
    Why TF-IDF here?
      - No external API needed → zero cost, offline capable
      - Interpretable: shows which terms drove retrieval
      - Sufficient for keyword-rich scientific text
    """

    def __init__(self, docs: list[dict]):
        self.docs = docs
        # Combine title + text + keywords for richer representation
        corpus = [
            f"{d['title']} {d['text']} {' '.join(d.get('keywords', []))}"
            for d in docs
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            stop_words="english",
            max_features=5000
        )
        self.doc_vectors = self.vectorizer.fit_transform(corpus)
        print(f"[Retriever] TF-IDF index built — vocab size: {len(self.vectorizer.vocabulary_)}")

    def retrieve(self, query: str, k: int = TOP_K) -> list[dict]:
        """Return top-k most relevant chunks for a query."""
        query_vec = self.vectorizer.transform([query])
        scores    = cosine_similarity(query_vec, self.doc_vectors).flatten()
        top_k_idx = np.argsort(scores)[::-1][:k]

        results = []
        for rank, idx in enumerate(top_k_idx):
            results.append({
                "rank"        : rank + 1,
                "score"       : round(float(scores[idx]), 4),
                "id"          : self.docs[idx]["id"],
                "source"      : self.docs[idx]["source"],
                "title"       : self.docs[idx]["title"],
                "text"        : self.docs[idx]["text"],
                "keywords"    : self.docs[idx].get("keywords", [])
            })
        return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONTEXT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved chunks into a structured context block for the LLM."""
    context_parts = []
    for chunk in retrieved_chunks:
        context_parts.append(
            f"--- CHUNK {chunk['rank']} (Relevance: {chunk['score']}) ---\n"
            f"Source : {chunk['source']}\n"
            f"Title  : {chunk['title']}\n"
            f"Content: {chunk['text']}\n"
        )
    return "\n".join(context_parts)


# ─────────────────────────────────────────────────────────────────────────────
# 4. GENERATOR  (Anthropic Claude)
# ─────────────────────────────────────────────────────────────────────────────

def generate_answer(query: str, context: str, client: anthropic.Anthropic) -> str:
    """Generate a grounded answer using Claude, conditioned on retrieved context."""
    user_message = (
        f"RETRIEVED CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        f"Answer the question using only the retrieved context above."
    )

    response = client.messages.create(
        model      = MODEL,
        max_tokens = MAX_TOKENS,
        system     = SYSTEM_PROMPT,
        messages   = [{"role": "user", "content": user_message}]
    )
    return response.content[0].text


# ─────────────────────────────────────────────────────────────────────────────
# 5. FULL RAG PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class DrugDiscoveryRAG:
    """
    End-to-end RAG system for drug discovery Q&A.
    
    Pipeline:
      Query → Retrieve (TF-IDF) → Build Context → Generate (Claude) → Answer
    """

    def __init__(self, kb_path: Path = KNOWLEDGE_BASE_PATH):
        self.docs      = load_knowledge_base(kb_path)
        self.retriever = TFIDFRetriever(self.docs)
        api_key        = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set.\n"
                "  export ANTHROPIC_API_KEY=sk-ant-..."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        print(f"[RAG] Pipeline ready. Model: {MODEL}\n")

    def query(self, question: str, k: int = TOP_K, verbose: bool = True) -> dict:
        """
        Run the full RAG pipeline for a question.
        
        Returns:
          dict with 'question', 'retrieved_chunks', 'context', 'answer'
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"QUERY: {question}")
            print(f"{'='*70}")

        # Step 1: Retrieve
        chunks  = self.retriever.retrieve(question, k=k)

        if verbose:
            print(f"\n[Retrieval] Top-{k} chunks:")
            for c in chunks:
                print(f"  #{c['rank']} score={c['score']:.4f} | {c['title'][:60]}...")

        # Step 2: Build context
        context = build_context(chunks)

        # Step 3: Generate
        if verbose:
            print("\n[Generation] Querying Claude...")

        answer  = generate_answer(question, context, self.client)

        if verbose:
            print(f"\n[ANSWER]\n{answer}\n")

        return {
            "question"         : question,
            "retrieved_chunks" : chunks,
            "context"          : context,
            "answer"           : answer
        }

    def batch_eval(self, questions: list[str]) -> list[dict]:
        """Run multiple queries and collect results for evaluation."""
        return [self.query(q, verbose=False) for q in questions]


# ─────────────────────────────────────────────────────────────────────────────
# 6. DEMO QUESTIONS
# ─────────────────────────────────────────────────────────────────────────────

DEMO_QUESTIONS = [
    "How does Bayesian uncertainty quantification improve drug candidate ranking?",
    "What molecular features are most important for predicting antiviral activity?",
    "What ML model was used for binary liquid mixture density prediction and what was its accuracy?",
    "How does RAG reduce hallucination in scientific Q&A systems?",
    "What DFT descriptors were used in the electrolyte screening pipeline?",
    "How do graph neural networks improve molecular property prediction over fingerprint methods?",
    "What ADMET properties are most critical for early drug discovery filtering?",
    "What vector database options exist for a RAG retrieval system?",
]


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Drug Discovery RAG Pipeline")
    parser.add_argument("--query",       type=str,  help="Single question to answer")
    parser.add_argument("--interactive", action="store_true", help="Interactive Q&A loop")
    parser.add_argument("--demo",        action="store_true", help="Run all demo questions")
    parser.add_argument("--k",           type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    rag = DrugDiscoveryRAG()

    if args.query:
        rag.query(args.query, k=args.k)

    elif args.interactive:
        print("Drug Discovery RAG — Interactive Mode (type 'quit' to exit)")
        while True:
            q = input("\nYour question: ").strip()
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                rag.query(q, k=args.k)

    elif args.demo:
        print("Running all demo questions...\n")
        for question in DEMO_QUESTIONS:
            result = rag.query(question, k=args.k)
            print("-" * 70)

    else:
        # Default: run first demo question as a quick test
        rag.query(DEMO_QUESTIONS[0], k=args.k)


if __name__ == "__main__":
    main()
