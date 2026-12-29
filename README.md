# Algorithm or Intention? A 36,941-Video Anatomy of YouTube Attention, Drift, and Habit Evolution

**Course:** DSA 210 — Introduction to Data Science (Sabancı University)  
**Author:** Erdal Berkay Kuş  
**Scope:** Personal YouTube Watch & Search History (2023–2026) enriched with YouTube Data API v3 & Official Academic Calendar

---

## 1. Motivation & Research Question

When we open YouTube, are we acting on deliberate intent, or are we stepping into an algorithmic loop? Across **3,439 viewing sessions** between 2023 and 2026, **88.6%** began passively—without any preceding search query.

This project investigates how **entry intent (search vs. passive)**, **time of day**, and **university final exam periods** shape:
1. Session length, video volume, and binge probability,
2. Category-level attention drift (**Markov chains**) and semantic topic drift (**TF-IDF cosine similarity**),
3. Latent viewer archetypes (**K-Means & PCA**) and start-of-session binge predictability (**Logistic Regression, KNN, Linear Regression**),
4. Whether the protective effect of intentional search holds up as a **causal effect** after adjusting for confounders (**Propensity Score Matching & IPW**).

---

## 2. Executive Summary (Key Findings)

| Dimension | Main Result | Statistical / Quantitative Evidence |
| :--- | :--- | :--- |
| **Intent Shield (Binge Risk)** | Passive sessions are nearly **2x more likely** to become binge sessions | **51.6%** (passive) vs. **29.9%** (search), $\chi^2 = 64.14$, $p = 1.16 \times 10^{-15}$ |
| **Attention Drift (Markov)** | Starting via search cuts Learning $\rightarrow$ Entertainment drift in half | **47.7% $\rightarrow$ 24.0%** (−23.8 pp); Learning retention **20.1% $\rightarrow$ 38.0%** (+18.0 pp) |
| **Late-Night Paradox (Solved via NLP)** | Late-night sessions (00:00–05:00) have fewer videos and half the Shorts, yet last longer and are **2x more semantically coherent** | Median duration **19.0 $\rightarrow$ 32.1 min** ($p = 6.51 \times 10^{-5}$); TF-IDF cosine similarity **0.106 $\rightarrow$ 0.227** ($p = 8.29 \times 10^{-9}$) |
| **Final Exam Effect** | Exact university final exam weeks significantly lengthen sessions (active semesters only, holidays excluded) | Median duration **28.0 $\rightarrow$ 39.0 min** (Welch $p = 0.027$, MW-U $p = 0.011$); late-night share rises **11.6% (holiday) $\rightarrow$ 14.9% (normal) $\rightarrow$ 19.2% (finals)** |
| **4-Year Habit Evolution** | Sharp structural shift from short-form dopamine loops to long-form consumption | Video-level Shorts share drops **~83% (2023) $\rightarrow$ ~26% (2026)**; median session rises **~4.5 $\rightarrow$ ~37 min** |
| **Causal Inference (PSM & IPW)** | Even after controlling for hour, year, exam period, first category, and first video duration/Shorts, search causally reduces bingeing | Binge ATE: Naive **−21.7 pp** $\rightarrow$ PSM **−18.8 pp** / IPW **−15.7 pp**; Duration ATE: PSM **−7.8 min** / IPW **−5.8 min** |

---

## 3. Data Collection, Enrichment & Methodological Iterations

Raw data was exported via **Google Takeout** (`watch-history.json` and `search-history.json`), cleaned of YouTube Ads (`29` records removed), and enriched via **YouTube Data API v3**:
* **Clean Watch Records:** `36,941` records (`31,466` unique video IDs; **87.9%** successfully retrieved via API).
* **Clean Search Records:** `3,421` YouTube search queries.
* **Sessionization Rule:** Consecutive videos separated by $>30$ minutes initiate a new session (`3,561` total sessions; `3,439` in 2023–2026).
* **Intent Matching:** A session is labeled `started_with_search = True` if a YouTube search occurred within the 5 minutes preceding session start (`pd.merge_asof`).

### Two Critical Mid-Project Data Quality Fixes
1. **Rescuing Shorts Detection via API:** Raw Takeout URLs contained `/shorts/` in **0%** of entries. Without API duration enrichment ($\le 60\text{s}$), short-form consumption would have been completely invisible.
2. **Eliminating the 20-Minute Censoring Artifact & Refining Exam Windows:** Initial ECDF inspection revealed an artificial pile-up at exactly 20 minutes caused by capping the final video of each session at 1,200 seconds. Raising the cap to 60 minutes (3,600 seconds) and replacing approximate exam windows with exact university final exam dates (excluding summer/winter breaks, with no summer school enrollment) removed the artifact and surfaced the true final-exam duration effect.

![Category Distribution, Duration Histogram, and ECDF](figures/01_categories_and_duration.png)
*Figure 1: Macro-category distribution (left) and smooth session duration histogram & ECDF after removing the 20-minute censoring artifact (mean = 29.8 min, median = 19.9 min).*

![Yearly Shorts Share and Session Duration Trends](figures/03_yearly_trends.png)
*Figure 2: Video-level Shorts share declined steadily from ~83% (2023) to ~26% (2026), accompanied by a sustained increase in median session length.*

---

## 4. Exploratory Data Analysis & Hypothesis Testing

Because viewing durations and video counts are heavily right-skewed, every numerical hypothesis was tested with both **Welch's t-test** and the non-parametric **Mann-Whitney U test** ($\alpha = 0.05$), alongside effect sizes (Cohen's $d$ and Cramér's $V$).

![Group Comparisons](figures/02_group_comparisons.png)
*Figure 3: Comparison of session duration, category switching, late-night behavior, and academic period late-night shares.*

| Test | Hypothesis / Comparison | Method | Group 1 (Mean / Med) | Group 2 (Mean / Med) | Effect ($d$ or $V$) | $p$-value (Welch / $\chi^2$) | $p$-value (MW-U) | Decision ($\alpha=0.05$) |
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
| **H5** | Search Start $\times$ Binge Session | Chi-Square | — | — | 0.137 | $1.16 \times 10^{-15}$ | — | **Reject $H_0$** |
| **H6** | Time Slot $\times$ First Macro Category | Chi-Square | — | — | 0.061 | $4.90 \times 10^{-5}$ | — | **Reject $H_0$** |

---

## 5. Attention Drift: Markov Transitions & NLP Semantic Coherence

### Category-Level Drift (Markov Chain — 25,262 Intra-Session Transitions)
Entertainment acts as the platform's primary gravity well, pulling **45.8%** of `Learning & Info` transitions and **47.8%** of `People & Blogs` transitions overall, whereas `Music` is the stickiest self-loop (**76.9%**). Crucially, entering via search dramatically weakens Entertainment's pull: `P(Entertainment | Learning & Info)` falls from **47.7%** to **24.0%** (**−23.8 pp**), while staying in `Learning & Info` nearly doubles from **20.1%** to **38.0%** (**+18.0 pp**).

![Markov Transition Matrix](figures/04_markov_transition_matrix.png)
*Figure 4: Overall Markov transition probabilities (left) and percentage-point shift when sessions begin with a search query (right).*

### Solving the Late-Night Paradox (TF-IDF Cosine Similarity — 35,983 Videos $\times$ 8,000 Terms)
Computing mean consecutive TF-IDF cosine similarity across `2,422` multi-video sessions confirms both behavioral mechanisms:
* **Search vs. Passive:** Mean semantic coherence nearly doubles (**0.2005 vs. 0.1072**, MW-U $p = 5.38 \times 10^{-11}$).
* **Late-Night vs. Day:** Late-night sessions are **more than twice as topically coherent** as daytime sessions (**0.2269 vs. 0.1059**, MW-U $p = 8.29 \times 10^{-9}$). Rather than mindless scrolling, late-night viewing consists of focused, single-topic deep dives.

![TF-IDF Semantic Coherence](figures/05_semantic_drift_nlp.png)
*Figure 5: Mean consecutive TF-IDF cosine similarity by entry intent (left) and time of day (right).*

---

## 6. Machine Learning & Causal Inference

### Unsupervised Learning: 4 Behavioral Archetypes (K-Means + PCA)
Standardized session features projected onto 2D PCA explain **63.8%** of total variance (PC1 = 37.9%, PC2 = 25.9%). While Silhouette peaks at $k=5$ (0.458), $k=4$ (Silhouette = 0.414) yields four sharply separated, interpretable viewer archetypes:

| Cluster | Archetype | Sessions ($n$) | Median Dur. (min) | Avg. Videos | Shorts Ratio | Cat. Switches | Late Night | Search Rate | Cosine Sim. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Algorithmic Shorts Marathon** | 771 | 20.57 | 33.22 | 0.69 | 14.37 | 0.01 | 0.04 | 0.03 |
| **1** | **Daytime Long-Form Focus** | 1,682 | 36.39 | 3.72 | 0.02 | 0.48 | 0.00 | 0.12 | 0.20 |
| **2** | **Quick Shorts Snack** | 658 | 1.87 | 3.80 | 0.87 | 1.16 | 0.00 | 0.14 | 0.04 |
| **3** | **Late-Night Deep Diver** | 328 | 32.12 | 4.94 | 0.16 | 0.94 | 1.00 | 0.19 | 0.24 |

![K-Means and PCA Clusters](figures/06_kmeans_pca_clusters.png)
*Figure 6: Elbow curve, Silhouette scores, and 2D PCA projection of the four session archetypes.*

### Supervised Learning: Predicting Binge Sessions at Entry (Zero Data Leakage)
Using **only features available at the moment a session begins** (`12` features: start hour, late night, weekend, final exam, year, search intent, first video category, first video duration, and whether the first video is a Short; class balance = **49.1%** binge):
* **KNN ($k=15$):** Accuracy = **0.642**, Precision = **0.651**, Recall = **0.586**, F1 = **0.617**, ROC-AUC = **0.689**
* **Logistic Regression:** Accuracy = **0.619**, Precision = **0.648**, Recall = **0.491**, F1 = **0.559**, ROC-AUC = **0.670**
* **Linear Regression (`est_watch_min`):** RMSE = **25.22 min**, $R^2$ = **0.283**

Logistic Regression coefficients identify `started_with_search` and starting with `Learning & Info` as the strongest **negative** predictors of bingeing, whereas `first_duration_min` and `first_is_short` drive binge risk upward.

![Supervised ML Results](figures/07_supervised_ml_results.png)
*Figure 7: Logistic Regression confusion matrix (left) and standardized log-odds coefficients for start-of-session binge prediction (right).*

### Causal Inference: Propensity Score Matching (PSM) & Inverse Probability Weighting (IPW)
To test whether search intent causally lowers bingeing—rather than merely reflecting confounding by time of day, year, or initial content type—we estimated propensity scores $e(X) = P(\text{Search}=1 \mid X)$ via logistic regression (`statsmodels`) controlling for `start_hour`, `is_late_night`, `is_weekend`, `is_final_exam`, `first_is_short`, `first_duration_min`, `year`, and `first_macro_clean`.

| Outcome Variable | Naive ATE | PSM ATE (1-NN) | IPW ATE |
| :--- | :---: | :---: | :---: |
| **Session Duration (min)** | −8.28 min | **−7.80 min** | **−5.80 min** |
| **Binge Probability (pp)** | −21.7 pp | **−18.8 pp** | **−15.7 pp** |

Both causal estimators attenuate the naive estimate slightly (confirming partial confounding) yet preserve a strong, robust protective effect of deliberate search.

![Causal Inference PSM and IPW](figures/08_causal_inference_psm_ipw.png)
*Figure 8: Propensity score overlap confirming positivity (left) and comparison of Naive, PSM, and IPW treatment effect estimates on binge probability (right).*

---

## 7. Actionable Takeaways, Limitations & Future Work

### 3 Data-Driven Personal Rules
1. **Bypass the Homepage:** Entering YouTube directly via search or subscriptions cuts Learning $\rightarrow$ Entertainment drift in half and causally reduces binge risk by **15.7–18.8 percentage points**.
2. **Manage Daytime Passive Zapping, Not Late-Night Viewing:** Fragmented attention is concentrated in daytime passive Shorts sessions (Cluster 0), whereas late-night viewing is topically coherent.
3. **Guard Final Exam Breaks:** Because sessions quietly expand by ~11 median minutes during final exam weeks, time-boxing breaks prevents unintended spillover.

### Limitations & Proposed N-of-1 Randomized Experiment
* **Observational Unobserved Confounders:** PSM and IPW adjust only for observed covariates; latent states such as fatigue or mood remain unobserved.
* **Watch-Time Estimation:** Takeout logs video start timestamps rather than exact playback end times, requiring duration estimation bounded by next-video gaps and a 60-minute final-video cap.
* **Next Step (30-Day N-of-1 RCT):** Randomly alternate odd/even days using a browser extension that hides the YouTube homepage feed (forcing search-only entry) versus the default homepage to obtain a true experimental ATE.

---

## 8. Repository Structure & Privacy Note

```text
dsa210-erdal-berkay-kus/
├── 01_data_exploration.ipynb        # Google Takeout cleaning & YouTube Data API v3 enrichment
├── 02_feature_engineering.ipynb     # Sessionization, search matching, macro-categories & exam calendar
├── 03_eda_and_hypothesis_tests.ipynb# OO-API visualizations (ECDF, boxplots, trends) & hypothesis tests
├── 04_markov_and_nlp_drift.ipynb    # Markov transition matrices & TF-IDF semantic coherence
├── 05_ml_and_causal_inference.ipynb # K-Means/PCA, LogReg/KNN/LinReg & PSM/IPW causal inference
├── figures/                         # High-resolution exported figures (01–08)
└── README.md                        # Full project report
