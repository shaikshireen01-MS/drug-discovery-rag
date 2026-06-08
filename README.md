# 🧬 Drug Discovery RAG Pipeline

> **Retrieval-Augmented Generation for Scientific Literature in Drug Discovery**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Anthropic](https://img.shields.io/badge/Claude-Sonnet%204-orange?logo=anthropic)](https://anthropic.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Notebook-Walkthrough-orange?logo=jupyter)](notebooks/drug_discovery_rag_walkthrough.ipynb)

**Author:** Shaik Shireen  
**Affiliation:** M.Sc. Data Science, University of Europe for Applied Sciences, Potsdam  
**Contact:** shaikshireen01@gmail.com | [LinkedIn](https://linkedin.com/in/shaikshireen)  
**ORCID:** [0009-0000-0438-1240](https://orcid.org/0009-0000-0438-1240)

---

## Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline that answers natural-language questions about drug discovery, antiviral research, and molecular machine learning — grounded strictly in the author's published research papers, patents, and curated domain literature.

Unlike direct LLM prompting (which can hallucinate molecular properties), this system:
- **Retrieves** the most relevant research passages before generating
- **Grounds** every answer in retrieved context
- **Attributes** each answer to its source paper/patent

The knowledge base is built directly from peer-reviewed publications authored by Shireen and her collaborators, including:
- An **Elsevier Next Materials (2026)** paper on ML-driven electrolyte screening
- A **GitHub pre-print** on Bayesian ML for hantavirus inhibitor discovery
- An **IJSRST (2026)** paper on binary liquid mixture density prediction
- Two **Indian patent applications** (No. 202541103130, 202641003372A)
- Domain literature on RAG, vector databases, GNNs, and ADMET prediction

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Drug Discovery RAG System                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│   User Question                                                   │
│        │                                                          │
│        ▼                                                          │
│  ┌─────────────┐    TF-IDF Embedding     ┌──────────────────┐   │
│  │    Query    │ ──────────────────────► │  TF-IDF Retriever│   │
│  │  Encoder   │                          │  (cosine sim.)   │   │
│  └─────────────┘                          └────────┬─────────┘   │
│                                                    │              │
│                                              top-k chunks         │
│                                                    │              │
│  ┌──────────────────────────────────────┐         │              │
│  │         Knowledge Base               │ ◄───────┘              │
│  │  • Elsevier paper (electrolyte ML)   │                         │
│  │  • Hantavirus inhibitor pre-print    │                         │
│  │  • Mixture density prediction paper  │                         │
│  │  • Patent applications               │                         │
│  │  • RAG / GNN / ADMET domain docs     │                         │
│  └──────────────────────────────────────┘                         │
│                                                                   │
│        top-k retrieved chunks                                     │
│                    │                                              │
│                    ▼                                              │
│          ┌──────────────────┐                                     │
│          │  Context Builder │  formats chunks into LLM prompt     │
│          └────────┬─────────┘                                     │
│                   │                                               │
│                   ▼                                               │
│       ┌─────────────────────────┐                                 │
│       │  Claude (Anthropic API) │  generates grounded answer      │
│       │  claude-sonnet-4-...    │  with source attribution        │
│       └─────────────────────────┘                                 │
│                   │                                               │
│                   ▼                                               │
│          Final Answer + Sources                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
drug-discovery-rag/
│
├── data/
│   └── knowledge_base.json         # 8 research paper chunks (KB)
│
├── src/
│   └── rag_pipeline.py             # Core RAG pipeline (retriever + generator)
│
├── notebooks/
│   └── drug_discovery_rag_walkthrough.ipynb   # Step-by-step Jupyter walkthrough
│
├── outputs/
│   └── retrieval_scores.png        # Cosine similarity visualisation
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/shaikshireen01-MS/drug-discovery-rag.git
cd drug-discovery-rag
pip install -r requirements.txt
```

### 2. Set API Key

Get a free key at [console.anthropic.com](https://console.anthropic.com):

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### 3. Run

**Single question:**
```bash
python src/rag_pipeline.py --query "How does Bayesian uncertainty quantification improve drug screening?"
```

**Interactive mode:**
```bash
python src/rag_pipeline.py --interactive
```

**All demo questions:**
```bash
python src/rag_pipeline.py --demo
```

**Jupyter Notebook:**
```bash
jupyter notebook notebooks/drug_discovery_rag_walkthrough.ipynb
```

---

## Example Output

```
======================================================================
QUERY: How does Bayesian uncertainty quantification improve drug candidate ranking?
======================================================================

[Retrieval] Top-3 chunks:
  #1 score=0.4821 | ML-driven virtual screening with Bayesian uncertainty...
  #2 score=0.3109 | AI-assisted theory-guided electrolyte screening via DFT...
  #3 score=0.1842 | Retrieval-Augmented Generation for Scientific Literature...

[Generation] Querying Claude...

[ANSWER]
Bayesian uncertainty quantification (BUQ) improves drug candidate ranking by 
providing calibrated confidence scores alongside each prediction, enabling 
researchers to distinguish high-confidence predictions from uncertain ones.

In the hantavirus virtual screening pipeline, Monte Carlo Dropout was applied 
to the ensemble classifier to generate probability distributions over activity 
predictions. This allowed the top-50 candidates to be ranked not just by 
predicted activity, but by predicted activity weighted by confidence — reducing 
the risk of advancing false positives into expensive wet-lab validation stages.

Similarly, in the electrolyte screening work (Elsevier, 2026), BUQ applied to 
the ensemble ML model reduced estimated wet-lab screening costs by ~60% by 
focusing experimental resources on candidates with both high predicted stability 
and high prediction confidence.

Source: Sk. Shireen et al. (2026) — Hantavirus pre-print; 
        Munnangi et al. (2026) — Next Materials, Elsevier.
```

---

## Demo Questions

| # | Question | Primary Source Retrieved |
|---|---|---|
| 1 | How does Bayesian UQ improve drug candidate ranking? | Hantavirus pre-print |
| 2 | What molecular features predict antiviral activity? | Hantavirus pre-print |
| 3 | What ML model achieved lowest MAE for mixture density? | IJSRST paper |
| 4 | How does RAG reduce hallucination in scientific Q&A? | Domain literature |
| 5 | What DFT descriptors were used in electrolyte screening? | Elsevier paper |
| 6 | How do GNNs improve molecular property prediction? | Domain literature |
| 7 | What ADMET properties filter early drug candidates? | Domain literature |
| 8 | What vector database options exist for RAG? | Domain literature |

---

## Technical Design Choices

| Component | Choice | Rationale |
|---|---|---|
| **Embeddings** | TF-IDF (scikit-learn) | No external embedding API, offline, interpretable |
| **Retrieval** | Cosine similarity | Fast, exact, suitable for <1000 chunks |
| **LLM** | Claude Sonnet 4 | High factual accuracy, long context, strong scientific reasoning |
| **Knowledge base** | JSON chunks | Simple, version-controllable, extensible |
| **Chunking** | Pre-chunked by paper section | Preserves scientific coherence per chunk |

### Upgrade Path to Production

```python
# Replace TF-IDF with semantic embeddings:
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')
embeddings = model.encode(corpus)

# Replace numpy cosine sim with FAISS ANN index:
import faiss
index = faiss.IndexFlatIP(embedding_dim)
index.add(embeddings)

# Or use LangChain end-to-end:
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
```

---

## Knowledge Base Sources

| ID | Publication | Venue | Year |
|---|---|---|---|
| doc_001 | AI-assisted electrolyte screening via DFT descriptors | **Elsevier Next Materials** | 2026 |
| doc_002 | ML virtual screening: Hantavirus inhibitor discovery | GitHub pre-print | 2026 |
| doc_003 | Structure-to-property prediction in binary liquid mixtures | **IJSRST** | 2026 |
| doc_004 | RAG for scientific literature (domain review) | Literature | — |
| doc_005 | GNNs and Transformers for molecular property prediction | Literature | — |
| doc_006 | ADMET property prediction methods | Literature | — |
| doc_007 | Vector similarity search and FAISS | Literature | — |
| doc_008 | ML-based electrolyte formulation screening system | **Indian Patent** 202541103130 | 2025 |

---

## Skills Demonstrated

- ✅ **RAG architecture** — end-to-end retrieval + generation pipeline
- ✅ **Prompt engineering** — system prompt, context grounding, source attribution
- ✅ **Vector similarity** — TF-IDF embeddings, cosine similarity retrieval
- ✅ **LLM API integration** — Anthropic Claude Sonnet 4 via Python SDK
- ✅ **Scientific knowledge grounding** — reduces hallucination vs. direct LLM
- ✅ **Modular design** — retriever / context builder / generator cleanly separated
- ✅ **Upgrade path** — documented production-scale improvements

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built as part of M.Sc. Data Science portfolio — University of Europe for Applied Sciences, Potsdam, 2026.*
