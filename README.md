# Algorithm or Intention? A 36,941-Video Anatomy of YouTube Attention, Drift, and Habit Evolution

**Course:** DSA 210 — Introduction to Data Science (Sabancı University)  
**Author:** Erdal Berkay Kuş  
**Scope:** Personal YouTube Watch & Search History (2023–2026) enriched with YouTube Data API v3 & Exact Academic Calendar

---

> ### 🚀 [Launch the Interactive Data Story & Live Binge Simulator ↗](https://berkaykus-cloud.github.io/dsa210-erdal-berkay-kus/)
> **Short on time?** Open the interactive GitHub Pages site above (no downloads required) to take the **20-second "Guess First" quiz**, explore the **4-year habit shift**, inspect **Markov & NLP drift**, and test the **Live Logistic Regression Binge Risk Simulator** directly in your browser.

---

## 1. The 30-Second Story

Across **3,439 viewing sessions** (2023–2026), **88.6%** of my YouTube sessions started passively—without searching for anything. This project investigates whether those first 5 seconds of entry intent shape session length, category drift (**Markov chains**), topic coherence (**TF-IDF cosine similarity**), latent viewer personas (**K-Means & PCA**), and whether the protective effect of searching holds up as a **causal effect** (**Propensity Score Matching & IPW**).

| Dimension | Key Finding | Evidence |
| :--- | :--- | :--- |
| **Intent Shield** | Passive sessions are nearly **2× more likely** to become binge sessions | **51.6%** (passive) vs. **29.9%** (search), $\chi^2 = 64.14$, $p = 1.16 \times 10^{-15}$ |
| **Markov Drift** | Entering via search cuts `Learning → Entertainment` drift in half | **47.7% → 24.0%** (−23.8 pp); Learning retention **20.1% → 38.0%** (+18.0 pp) |
| **Late-Night Paradox** | Late-night (00–05) has fewer videos & half the Shorts, yet lasts longer and is **>2× more coherent** | Median **19.0 → 32.1 min** ($p = 6.51 \times 10^{-5}$); TF-IDF cosine **0.106 → 0.227** ($p = 8.29 \times 10^{-9}$) |
| **Final Exam Effect** | Exact university final exam weeks significantly extend sessions (breaks excluded) | Median **28.0 → 39.0 min** (MW-U $p = 0.011$); late-night share rises **11.6% → 14.9% → 19.2%** |
| **4-Year Habit Shift** | Sharp move from short-form dopamine loops to long-form viewing | Video-level Shorts **83.5% (2023) → 26.1% (2026)**; median session **4.5 → 37.5 min** |
| **Causal Robustness** | Controlling for hour, year, exams, first category, and first video length/Shorts preserves the effect | Binge ATE: Naive **−21.7 pp** → PSM **−18.8 pp** / IPW **−15.7 pp**; Duration: **−7.8 / −5.8 min** |

---

## 2. Two Data Engineering Traps Caught Mid-Project

1. **Rescuing Shorts Detection via API (`0%` → `83.5%` in 2023):** Raw Google Takeout URLs contained `/shorts/` in **0%** of records. Enriching `31,466` unique video IDs via **YouTube Data API v3** (**87.9%** coverage) recovered exact durations ($\le 60\text{s}$) and unlocked the entire longitudinal trend.
2. **Eliminating a 20-Minute Censoring Artifact & Refining Exam Windows:** Early ECDF plots revealed an artificial pile-up at 20.0 minutes from capping each session's final video at 1,200s. Raising the cap to 60 minutes (3,600s) and replacing approximate exam windows with **exact Sabancı University final exam dates** (active semesters only, no summer school) smoothed the distribution and surfaced the true final-exam duration effect.

<details>
<summary><strong>Click to expand data pipeline & sessionization specs</strong></summary>

* **Clean Watch Records:** `36,941` records (`29` YouTube Ad entries removed).
* **Clean Search Records:** `3,421` YouTube search queries.
* **Sessionization Rule:** Consecutive videos separated by $>30$ minutes initiate a new session (`3,561` total; `3,439` in 2023–2026).
* **Intent Matching:** `started_with_search = True` if a search query occurred within the 5 minutes preceding session start (`pd.merge_asof`).
* **Binge Definition:** `is_binge = True` if `est_watch_min >= 45` or `video_count >= 10` (`49.1%` class balance in 2023–2026).

</details>

![Yearly Shorts Share and Session Duration Trends](figures/03_yearly_trends.png)
*Figure 1: Video-level Shorts share fell from 83.5% (2023) to 26.1% (2026) while median session duration rose from 4.5 min to 37.5 min.*

---

## 3. Attention Drift (Markov) & Solving the Late-Night Paradox (NLP)

Across **25,262 intra-session transitions**, `Entertainment` acts as the platform's primary gravity well (pulling 45.8% of `Learning & Info` and 47.8% of `People & Blogs` transitions), while `Music` is the stickiest self-loop (**76.9%**). Entering via search cuts `P(Entertainment | Learning & Info)` from **47.7% to 24.0%** (**−23.8 pp**) and nearly doubles focus retention (**20.1% → 38.0%**).

![Markov Transition Matrix](figures/04_markov_transition_matrix.png)
*Figure 2: Overall Markov transition probabilities (left) and percentage-point shift under search entry (right).*

Consecutive **TF-IDF cosine similarity** (`35,983` videos × `8,000` terms across `2,422` multi-video sessions) solves the **Late-Night Paradox**: late-night sessions (00:00–05:00) are **more than twice as topically coherent** as daytime sessions (**0.2269 vs. 0.1059**, MW-U $p = 8.29 \times 10^{-9}$)—indicating focused single-topic deep dives rather than erratic Shorts scrolling.

![TF-IDF Semantic Coherence](figures/05_semantic_drift_nlp.png)
*Figure 3: Mean consecutive TF-IDF cosine similarity by entry intent (left) and time of day (right).*

<details>
<summary><strong>Click to expand full EDA figures & 11-test hypothesis testing table (Welch t, Mann-Whitney U, Chi-Square)</strong></summary>

![Category Distribution, Duration Histogram, and ECDF](figures/01_categories_and_duration.png)
![Group Comparisons](figures/02_group_comparisons.png)

| Test | Comparison | Method | Group 1 (Mean / Med) | Group 2 (Mean / Med) | Effect ($d$ or $V$) | $p$-value (Welch / $\chi^2$) | $p$-value (MW-U) | Decision ($\alpha=0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **H1a** | Passive vs. Search: Duration (min) | Welch $t$ / MW-U | 30.70 / 21.22 | 22.42 / 9.35 | −0.287 | $7.79 \times 10^{-8}$ | $1.25 \times 10^{-12}$ | **Reject $H_0$** |
| **H1b** | Passive vs. Search: Video count | Welch $t$ / MW-U | 11.09 / 4.00 | 5.59 / 2.00 | −0.354 | $7.04 \times 10^{-16}$ | $5.32 \times 10^{-14}$ | **Reject $H_0$** |
| **H1c** | Passive vs. Search: Category switches | Welch $t$ / MW-U | 4.04 / 1.00 | 1.67 / 0.00 | −0.326 | $6.93 \times 10^{-15}$ | $1.15 \times 10^{-9}$ | **Reject $H_0$** |
| **H2a** | Day vs. Late Night: Duration (min) | Welch $t$ / MW-U | 29.08 / 19.01 | 35.92 / 32.12 | +0.231 | $6.51 \times 10^{-5}$ | $5.35 \times 10^{-6}$ | **Reject $H_0$** |
| **H2b** | Day vs. Late Night: Video count | Welch $t$ / MW-U | 10.87 / 3.00 | 6.70 / 2.00 | −0.259 | $1.84 \times 10^{-7}$ | $3.37 \times 10^{-8}$ | **Reject $H_0$** |
| **H2c** | Day vs. Late Night: Shorts ratio | Welch $t$ / MW-U | 0.36 / 0.00 | 0.18 / 0.00 | −0.483 | $8.00 \times 10^{-19}$ | $6.09 \times 10^{-14}$ | **Reject $H_0$** |
| **H3a** | Normal Sem. vs. Final Exam: Duration (min) | Welch $t$ / MW-U | 33.94 / 27.98 | 38.90 / 38.98 | +0.177 | $2.74 \times 10^{-2}$ | $1.10 \times 10^{-2}$ | **Reject $H_0$** |
| **H3b** | Normal Sem. vs. Final Exam: Video count | Welch $t$ / MW-U | 9.55 / 2.00 | 9.25 / 4.00 | −0.019 | $7.96 \times 10^{-1}$ | $6.46 \times 10^{-2}$ | Fail to reject |
| **H4a** | Final Exam $\times$ Late Night (Active Sem.) | Chi-Square | — | — | 0.038 | $1.71 \times 10^{-1}$ | — | Fail to reject ($n_{\text{final}}=182$) |
| **H5** | Search Entry $\times$ Binge Session | Chi-Square | — | — | 0.137 | $1.16 \times 10^{-15}$ | — | **Reject $H_0$** |
| **H6** | Time Slot $\times$ First Macro Category | Chi-Square | — | — | 0.061 | $4.90 \times 10^{-5}$ | — | **Reject $H_0$** |

</details>

---

## 4. Machine Learning & Causal Inference

### Four Viewer Archetypes (K-Means + 2D PCA — 63.8% Variance Explained)

| Cluster | Archetype | Sessions ($n$) | Median Dur. | Avg. Videos | Shorts Ratio | Cat. Switches | Search Rate | Cosine Sim. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Algorithmic Shorts Marathon** | 771 | 20.6 min | 33.2 | 69% | 14.4 | 4% | 0.03 |
| **1** | **Daytime Long-Form Focus** | 1,682 | 36.4 min | 3.7 | 2% | 0.5 | 12% | 0.20 |
| **2** | **Quick Shorts Snack** | 658 | 1.9 min | 3.8 | 87% | 1.2 | 14% | 0.04 |
| **3** | **Late-Night Deep Diver** *(100% night)* | 328 | 32.1 min | 4.9 | 16% | 0.9 | 19% | 0.24 |

![K-Means and PCA Clusters](figures/06_kmeans_pca_clusters.png)
*Figure 4: Elbow curve, Silhouette scores (k=4: 0.414, peak at k=5: 0.458), and 2D PCA projection.*

### Zero-Leakage Binge Prediction & Causal Estimation (PSM / IPW)
Using **only 12 features known at second 0 of a session** (`start_hour`, `is_late_night`, `is_weekend`, `is_final_exam`, `year`, `started_with_search`, `first_is_short`, `first_duration_min`, and `first_macro_clean`):
* **KNN ($k=15$):** Accuracy = **0.642**, F1 = **0.617**, **ROC-AUC = 0.689**
* **Logistic Regression:** Accuracy = **0.619**, F1 = **0.559**, **ROC-AUC = 0.670** *(live in the [Interactive Simulator](https://berkaykus-cloud.github.io/dsa210-erdal-berkay-kus/#simulator))*
* **Linear Regression (`est_watch_min`):** RMSE = **25.22 min**, **$R^2$ = 0.283**

Adjusting for all start-of-session confounders via **Propensity Score Matching (1-NN PSM)** and **Inverse Probability Weighting (IPW)** confirms that search intent causally reduces bingeing (**−18.8 pp PSM / −15.7 pp IPW**) and session length (**−7.8 min PSM / −5.8 min IPW**).

![Causal Inference PSM and IPW](figures/08_causal_inference_psm_ipw.png)
*Figure 5: Propensity score overlap confirming positivity (left) and Naive vs. PSM/IPW treatment effect on binge probability (right).*

<details>
<summary><strong>Click to view Supervised ML Confusion Matrix & Standardized Coefficients</strong></summary>

![Supervised ML Results](figures/07_supervised_ml_results.png)

</details>

---

## 5. Personal Rules, Limitations & Future N-of-1 Experiment

* **3 Actionable Rules:** (1) Bypass the homepage via search/subscriptions to halve `Learning → Entertainment` drift and cut binge risk by 15.7–18.8 pp; (2) manage daytime passive Shorts zapping (Cluster 0) rather than blaming late-night deep dives; (3) time-box breaks during final exam weeks when sessions quietly expand by +11 median minutes.
* **Limitations & Next Step (30-Day N-of-1 RCT):** Observational methods (PSM/IPW) cannot control for unobserved states like fatigue or mood, and Takeout lacks exact playback-end timestamps. The natural experimental follow-up is a **30-day single-subject A/B test** alternating days with a homepage-hiding browser extension (forced search entry) versus the default feed.

---

## 6. Repository Structure & Privacy

```text
dsa210-erdal-berkay-kus/
├── index.html                        # Interactive GitHub Pages web story & Live Binge Simulator
├── 01_data_exploration.ipynb         # Google Takeout cleaning & YouTube Data API v3 enrichment
├── 02_feature_engineering.ipynb      # Sessionization, search matching, macro-categories & exam calendar
├── 03_eda_and_hypothesis_tests.ipynb # OO-API visualizations & Welch/MW-U/Chi-Square hypothesis tests
├── 04_markov_and_nlp_drift.ipynb     # Markov transition matrices & TF-IDF semantic coherence
├── 05_ml_and_causal_inference.ipynb  # K-Means/PCA, LogReg/KNN/LinReg & PSM/IPW causal inference
├── figures/                          # High-resolution English analytical figures (01–08)
└── README.md                         # Executive summary & full report
```

> **Privacy & Reproducibility:** Raw Google Takeout JSON files, intermediate `.parquet` logs, and API keys are excluded from this repository. To reproduce the pipeline on your own data, export `watch-history.json` and `search-history.json` from Google Takeout and run notebooks `01`–`05` sequentially in Google Colab.
