# Tensor-RAG: Multi-Factor Retrieval and Abstention via Arithmetic Tensor Geometry

[![arXiv](https://img.shields.io/badge/arXiv-cs.IR-b31b1b.svg)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code and manuscript repository for **Tensor-RAG**, a multi-factor retrieval and selective abstention framework inspired by the planar cost formulation of **Arithmetic Tensor Geometry (ATG)**.

Instead of collapsing every document into a single dense vector, Tensor-RAG represents documents and queries as three-factor tensors:

$$D = A \otimes B \otimes C, \qquad Q = Q_A \otimes Q_B \otimes Q_C$$

* **Semantics ($A$, *what*):** Dense text embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim).
* **Provenance ($B$, *where*):** 4-dimensional source metadata vector `[trust, recency, type, author_verified]` scored via an asymmetric lack-of-trust penalty ($d_B$).
* **Affordance ($C$, *what for*):** Task/operational utility embeddings controlled by $w_C \ge 0$.

<p align="center">
  <img src="figures/figure1.jpeg" width="90%" alt="Traditional Single-Vector Collapse vs. Three-Factor Tensor Representation" />
</p>

---

## Core Retrieval Cost & Abstention Verifier

Candidates are ranked by ascending ATG-motivated cost:

$$\mathrm{Cost}(Q, D) = 0.75 \cdot \left(d_A + d_B + w_C \cdot d_C\right)$$

where $d_A = 1 - \cos(Q_A, D_A)$, $d_C = 1 - \cos(Q_C, D_C)$, and $d_B$ is an asymmetric lack-of-trust penalty.  
Beyond ranking, the minimum cost across candidates serves as a threshold-based abstention gate ($\min \mathrm{Cost}(Q, D) > \tau$).

---

## Main Results

All experiments are **leak-free** (fixed seed `42`, `batch_size=64`). On HotpotQA, gold and distractor Wikipedia paragraphs share identical provenance metadata $B$ to prevent label leakage; only the injected untrusted blog receives low $B$.

### 1. HotpotQA — Provenance Robustness ($n = 495$, $w_C = 0.0$, $\tau = 1.2$)

| Method | Recall@2 | Recall@5 | Mean TRC | Refusal Rate |
| :--- | :---: | :---: | :---: | :---: |
| Baseline ($A$ only, Adversarial) | 0.899 | 0.983 | — | — |
| **Tensor-RAG ($A+B$, Adversarial)** | **0.935** | **0.987** | **0.564** | **0%** |
| *Gain (Adversarial)* | **+3.64 pp** | **+0.40 pp** | — | — |
| Baseline ($A$ only, Clean) | 0.935 | — | — | — |
| Tensor-RAG ($A+B$, Clean) | 0.935 | — | 0.516 | 0% |
| *Gain (Clean)* | *0.00 pp* | — | — | — |

### 2. Controlled Tool-Use Benchmark — Affordance Matching ($n = 500$, 5 affordances)

| Method | Recall@1 | Mean TRC |
| :--- | :---: | :---: |
| Baseline ($A$ only) | 0.860 | — |
| Tensor-RAG ($A+B$, $w_C = 0.0$) | 0.860 | 0.695 |
| **Tensor-RAG ($A+B+C$, $w_C = 1.0$)** | **1.000** | **1.040** |
| *Gain ($w_C = 1.0$ vs. $w_C = 0.0$)* | **+14.0 pp** | — |

> **Note on Scope:** Empirical validation of the abstention verifier on unanswerable, hallucination-prone benchmarks (e.g., HaluEval) and noisy real-world API catalogs (e.g., APIBench / API-Bank) is left as future work.

---

## Repository Structure

```text
Tensor-RAG/
├── README.md
├── requirements.txt
├── tensor-rag-v0.3-parallel.py   # Clean, leak-free reproducible script (v0.3)
├── figures/
│   ├── figure1.jpeg
│   ├── figure2.jpeg
│   └── figure3.jpeg
└── paper/
    ├── tensor_rag.tex
    └── Tensor_RAG__Multi_Factor_Retrieval_and_Abstention_via_Arithmetic_Tensor_Geometry.pdf
