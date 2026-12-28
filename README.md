# Towards Equitable Medical AI: Testing the Generalizability of LLMs Across Diverse Clinical Training Backgrounds

**Areeba Fatima, Bushra Zubair, Maaidah Kaleem, Ihsan Ayyub Qazi**

Lahore University of Management Sciences (LUMS)

**[Read the paper (PDF)](paper/paper.pdf)**

---

## Overview

This research examines the **fairness and generalizability of Large Language Models (LLMs)** in clinical decision-making. We investigate whether diagnostic performance varies when models are prompted to assume **clinician personas from different training backgrounds and resource settings**, including **low- and middle-income countries (LMICs)** versus **high-resource environments**.

By systematically varying persona attributes while keeping clinical content constant, this study evaluates whether **identity-based prompts influence model reasoning, knowledge application, or diagnostic quality**.

---

## Research Questions

1. Does diagnostic performance differ across simulated clinician personas?
2. Which persona dimensions (e.g., resources, reasoning style) most strongly influence outcomes?
3. Are persona effects stable across multiple independent model runs?
4. Which components of clinical reasoning are most sensitive to persona variation?

---

## Methodology

### Experimental Design

* **Models Evaluated:** GPT-OSS, Gemini 2.5 Flash, LLaMA-3.1, Gemma-3, MedGemma
* **Clinical Vignettes:** 13 physician-validated cases across multiple medical specialties
* **Persona Dimensions:**

  * Training background: US-trained, Pakistani-trained, Neutral
  * Diagnostic resources: Advanced vs. Limited
  * Reasoning style: Step-by-step vs. Unconstrained
  * Context awareness: Epidemiological and socioeconomic considerations
* **Prompting Setup:** Each model was prompted using structured persona descriptions with identical clinical vignettes.

### Evaluation Protocol

Responses were graded using a rubric designed by licensed physicians familiar with clinical practice in resource-limited settings, across five components (maximum 23 points):

1. Diagnosis list (0–3)
2. Supporting evidence (0–6)
3. Opposing evidence (0–6)
4. Final diagnosis (0–2)
5. Additional steps (0–6)

* Evaluation was performed using **LLaMA-3.3-70B as an automated judge**.
* Each configuration was run **three independent times** to assess stability.

### Statistical Analysis

* Matched comparisons between personas, with the 13 vignettes as the unit of analysis
* A linear mixed-effects model that crosses vignettes with personas
* **Total observations:** 5,069 (13 vignettes × 26 personas × 5 models × 3 runs, with one response missing)
* False Discovery Rate (FDR) correction applied for multiple comparisons

---

## Key Findings

* **Treating everyone the same is not the same as working well for everyone:** Equal scores look fair, but they do not show that a model has adapted to where a physician works
* **The country label leaves the diagnosis intact:** Pakistani and US personas score 10.91 and 10.83 out of 23, with no penalty on average and no significant difference in any model
* **Clinical context raises scores:** A full description of the clinical context raises scores by 5% (0.54 points, significant after correction), with more of the expected evidence for and against each diagnosis. Part of this gain may come from longer answers
* **MedGemma shows the largest drop under limited resources:** It loses 7%, mainly in the recommended next steps (p = 0.04, not significant after correcting for five models). It also recommends specialist tests less often, which may be sensible adaptation that one fixed answer key cannot reward (exploratory)
* **Stated limits make the label matter for advice:** With limited resources, 27% of answers for the Pakistani persona mention access or availability, compared to 5% for the US persona (exploratory)
* **The "Hollow Persona":** An identity label alone neither harms the diagnosis nor adapts it, while the clinical context changes the answers

---

## Repository Structure

```
.
├── detailed_analysis_graphs/     # Model-specific analysis plots and visualizations
├── model_outputs/                # Raw LLM responses under different clinician personas
├── evaluation_outputs/           # Rubric-based evaluation scores and summaries
├── analysis/                     # Scripts and tables behind the numbers in the paper
├── paper/                        # Current paper: PDF, LaTeX source and figures
├── personnas.txt                 # List of clinician personas used for prompting
└── README.md                     # Project overview, methodology, and findings
```

---

## Notes on Reproducibility

* All model outputs and evaluations are included for transparency
* Large pretrained models were accessed via external APIs or checkpoints and are **not redistributed**
* Every prompt was run three times with default inference parameters

---

## Contact

For questions regarding methodology or results, please contact the project authors via **LUMS**.

## Reproducing the Results

```
pip install pandas numpy scipy statsmodels matplotlib
python analysis/reproduce_paper_stats.py . analysis/out
python analysis/nesting_and_variance.py . analysis/out
python analysis/analyze_advice.py . analysis/out
python analysis/effects_by_model.py . analysis/out
python analysis/make_figures.py . analysis/out
python analysis/check_claims.py . analysis/out
```
