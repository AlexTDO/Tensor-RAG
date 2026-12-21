<div align="center">

# Tensor-RAG
### Gated Retrieval for Robust RAG: A Tensor Decomposition over Similarity, Trust, and Context

**Alex Tito de Oliveira**  
Independent Researcher — Natal, RN, Brazil  
[alextito.geo.ml.ai@gmail.com](mailto:alextito.geo.ml.ai@gmail.com)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v2)-b31b1b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](./Gated_Retrieval_for_Robust_RAG__A_Tensor_Decomposition_over_Similarity__Trust__and_Context.pdf)
[![LaTeX](https://img.shields.io/badge/Source-LaTeX%20%2B%20BibTeX-008080?style=for-the-badge&logo=latex&logoColor=white)](./main.tex)
[![Notebook](https://img.shields.io/badge/Reproducibility-Jupyter%20Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./Tensor_RAG.ipynb)
[![Dataset](https://img.shields.io/badge/Benchmark-HotpotQA-2E8B57?style=for-the-badge)](https://hotpotqa.github.io/)

</div>

---

## Overview

Dense Retrieval-Augmented Generation (RAG) typically ranks candidate passages by semantic similarity alone, leaving systems vulnerable to adversarial passages with high lexical or semantic overlap but untrustworthy claims.

**Tensor-RAG** replaces additive fusion with a **multiplicative-gated retriever** formulated as a rank-$R$ **Canonical Polyadic (CP) tensor decomposition** over three factors:

* **$A$ (Similarity):** document embedding (`all-MiniLM-L6-v2`, 384-dim)
* **$B$ (Trust / Provenance Gate):** 4-dim synthetic trust vector (`[0.90, ...]` for gold vs. `[0.10, ...]` for distractors and adversaries)
* **$C$ (Query Context):** query embedding (`all-MiniLM-L6-v2`, 384-dim)

$$\mathrm{score}(a, b, c) = \sum_{r=1}^{R} U_r(a)\, V_r(b)\, Z_r(c)$$

Because each rank component multiplies $U_r(a)$, $V_r(b)$, and $Z_r(c)$, a low trust projection dampens that component even when topical similarity is high. A dense 3rd-order tensor over $(384, 4, 384)$ would require **589,824** entries; with rank $R=16$, the factored CP representation uses only **12,352** parameters and scores $N$ candidates in $\mathcal{O}(NR)$ time after encoding.

---

## Key Results (HotpotQA, $n = 450$ Test Queries)

Evaluated on **500 questions** from the HotpotQA validation set (distractor setting), augmented with 1 synthetic adversarial passage per query (**11 candidates/query**, **5,463 total**; 50 validation and 450 test queries, `seed=7`). Models are trained with **BPR loss** using Adam ($\mathrm{lr}=10^{-3}$, weight decay $10^{-4}$, batch size `32`, early stopping `patience=3`, `FORCE_RETRAIN=True`).

| Model | R@5 (↑) | AdvTop1 (↓) | AdvTop5 (↓) |
| :--- | :---: | :---: | :---: |
| Cosine ($A \cdot C$) | 0.978 | 0.044 | 0.409 |
| Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | **0.993** | 0.022 | **0.307** |
| Sum (fixed, degenerate mean-pool ref.) | 1.000 | 0.000 | 0.393 |
| Sum-trained ($R=1$) | 0.929 | 0.027 | 0.407 |
| No-B (trust ablated) | 0.911 | 0.047 | 0.398 |
| No-C (context ablated) | 0.927 | 0.020 | 0.316 |
| No-A (similarity ablated) | 0.540 | 0.004 | 0.004 |
| **Full ($R=16$)** | **0.964** | **0.016** | **0.351** |

> **Core Takeaway:** **$A$ retrieves, $C$ disambiguates, and $B$ filters.** Removing $A$ collapses recall (`0.540`), removing $B$ degrades both recall (`0.911`) and top-1 adversarial exposure (`0.047`), and removing $C$ drops recall to `0.927` (`0.020` AdvTop1). Compared to Cross-Encoder (`0.993` R@5 / `0.022` AdvTop1), **Full ($R=16$)** achieves stronger top-1 adversarial protection at factored $\mathcal{O}(NR)$ cost.

<p align="center">
  <img src="./fig_models_comparison.png" alt="Model Comparison on HotpotQA (n=450)" width="95%">
</p>

---

## Training Convergence

For `Full (R=16)`, validation BPR loss decreases from `0.6841` (epoch 1) to a minimum of **`0.3883`** (epoch 14), triggering early stopping at **epoch 17**. For `Sum-trained (R=1)`, training runs to epoch 20 (`0.5631` final val loss; best checkpoint `0.549` at epoch 18).

<p align="center">
  <img src="./fig_training_curves.png" alt="Training and Validation BPR Loss Trajectories" width="95%">
</p>

---

## Controlled Scenarios

Probing how the learned CP factors balance similarity ($A$), trust ($B$), and query alignment ($\alpha$):

| Scenario | Setup | Win rate (`Doc2`) |
| :--- | :--- | :---: |
| **Scenario 5** | `Doc1` ($A\cos=0.90, B=0.10$) vs. `Doc2` ($A\cos=0.65, B=0.85$) | **56.7%** (`255/450`) |
| **Scenario 7** ($\alpha = 0.0$) | $C_{\mathrm{amb}} = \alpha C_{\mathrm{true}} + (1-\alpha)\epsilon$ (pure noise) | **86.4%** (`389/450`) |
| **Scenario 7** ($\alpha = 0.3$) | Heavily corrupted query context | **75.3%** (`339/450`) |
| **Scenario 7** ($\alpha = 0.6$) | Moderate alignment | **42.7%** (`192/450`) |
| **Scenario 7** ($\alpha = 1.0$) | Clean query context | **27.1%** (`122/450`) |

<p align="center">
  <img src="./fig_scenario7_alpha.png" alt="Scenario 7: Preference for Doc2 vs. Query Alignment alpha" width="82%">
</p>

---

## Selective Abstention

Refusing to answer when the top-1 retrieval score falls below threshold $\tau$ ($s_{\max} < \tau$) yields consistently higher refusal rates on queries lacking gold evidence (`0.051` vs. `0.020` at $\tau=0.007$; `0.100` vs. `0.069` at $\tau=0.020$; `0.144` vs. `0.102` at $\tau=0.034$).

<p align="center">
  <img src="./fig_abstention_curve.png" alt="Selective Abstention Curve on Test Queries (n=450)" width="84%">
</p>

---

## Repository Structure

```text
Tensor-RAG/
├── Gated_Retrieval_for_Robust_RAG__A_Tensor_Decomposition_over_Similarity__Trust__and_Context.pdf
├── main.tex                      # Manuscript LaTeX source (pdfLaTeX)
├── references.bib                # BibTeX bibliography
├── Tensor_RAG.ipynb              # Reproducibility notebook (Colab / Jupyter)
├── fig_training_curves.png       # Figure 1: BPR loss convergence
├── fig_models_comparison.png     # Figure 2: R@5 vs. AdvTop1 comparison
├── fig_scenario7_alpha.png       # Figure 3: Scenario 7 alignment sensitivity
├── fig_abstention_curve.png      # Figure 4: Selective abstention sweep
└── README.md

## Limitations & Roadmap

* **Synthetic $B$ signal:** Non-gold distractors and adversarial passages share a `0.10` trust value in this prototype; future work should learn $B$ from real provenance or verifier signals.
* **Scope:** Evaluate stronger LLM-generated adversaries, BM25/hybrid baselines, and additional multi-hop benchmarks.

## How to Cite

```bibtex
@misc{oliveira2026tensorrag,
  title  = {Gated Retrieval for Robust RAG: A Tensor Decomposition over Similarity, Trust, and Context},
  author = {Oliveira, Alex Tito de},
  year   = {2026},
  url    = {[https://github.com/AlexTDO/Tensor-RAG](https://github.com/AlexTDO/Tensor-RAG)}
}
