# Algorithm or Intention? A 36,941-Video Study of YouTube Attention

**Course:** DSA 210: Introduction to Data Science (Sabancı University)  
**Author:** Erdal Berkay Kuş  
**Data:** Personal YouTube Watch & Search History (2023 to 2026), YouTube Data API v3, Official Academic Calendar

---

> ### [Open the Interactive Story & Live Binge Simulator ↗](https://berkaykus-cloud.github.io/dsa210-erdal-berkay-kus/)
> **Start here for the 2-minute experience** (no downloads required): take the **20-second quiz**, toggle **Passive vs. Search**, explore **4 viewer personas**, and test the **Live Logistic Regression "Binge" Risk Simulator** directly in your browser.

---

## At a Glance

Across **3,439 viewing sessions** (2023 to 2026), **88.6%** of my YouTube sessions started passively, with no prior search. This project tests whether those first 5 seconds of intent shape "binge" risk, distraction drift, and topic focus, and whether the effect holds up as a **causal relationship**.

> **Quick Definition:** A **"binge"** session is defined as watching **45+ minutes** or **10+ videos** in one sitting. A new session starts after a 30-minute break.

| Dimension | Key Finding | Evidence |
| :--- | :--- | :--- |
| **Intent Shield** | Passive sessions are nearly **2x more likely** to turn into "binge" sessions | **51.6%** vs. **29.9%**, $\chi^2 = 64.14$, $p = 1.16 \times 10^{-15}$ |
| **Attention Drift** | Searching first cuts `Learning → Entertainment` drift in half | **48% → 24%** (47.7% to 24.0%); Learning retention **20.1% → 38.0%** |
| **Late-Night Paradox** | Late-night sessions (00:00 to 05:00) have half the Shorts yet **+114% higher topic focus** | Median **19.0 → 32.1 min**; TF-IDF similarity **0.106 → 0.227** ($p = 8.29 \times 10^{-9}$) |
| **Final Exam Gravity** | Exact final exam weeks add **+11 median minutes** per session (breaks excluded) | **28.0 → 39.0 min** (MW-U $p = 0.011$); late-night share **11.6% → 14.9% → 19.2%** |
| **4-Year Habit Shift** | Clear pivot from short-form scrolling to long-form viewing | Shorts **83.5% (2023) → 26.1% (2026)**; median session **4.5 → 37.5 min** |
| **Causal Proof** | Matching sessions by hour, year, exams, category & first video length preserves the effect | "Binge" risk drop (percentage points, pp): Raw **-21.7 pp** → PSM **-18.8 pp** / IPW **-15.7 pp** |

---

## Visual Highlights

![Markov Transition Matrix](figures/04_markov_transition_matrix.png)
*Entering via search cuts Learning to Entertainment distraction in half (47.7% to 24.0%) and nearly doubles focus retention (20.1% to 38.0%).*

![Causal Inference PSM and IPW](figures/08_causal_inference_psm_ipw.png)
*Even after controlling for start-of-session factors, Propensity Score Matching (-18.8 percentage points) and IPW (-15.7 percentage points) confirm a strong protective effect of deliberate search.*

---

## Technical Deep Dive (Expandable)

<details>
<summary><strong>Data Pipeline & Two Mid-Project Fixes (Notebooks 01 and 02)</strong></summary>

* **Dataset:** `36,941` clean watch records (`29` ads removed), `3,421` search queries, `31,466` unique video IDs (**87.9%** enriched via YouTube Data API v3).
* **Sessionization & Matching:** A break longer than 30 minutes starts a new session (`3,439` sessions in 2023 to 2026); search intent is matched if a YouTube search occurred within 5 minutes before session start (`pd.merge_asof`). "Binge" = `est_watch_min >= 45` or `video_count >= 10` (`49.1%` positive class).
* **Fix 1 (Rescuing Shorts Detection):** At first, my history showed 0% Shorts because Google exports Shorts with regular video links, leaving no Shorts tag. Getting real video lengths for 31,466 videos via the YouTube API rescued the entire 4-year trend.
* **Fix 2 (Removing a Fake 20-Minute Wall & Refining Exam Dates):** An early distribution check spotted an unnatural spike right at 20 minutes caused by a tight cap on each session's last video. Raising the cap to 60 minutes and adding exact Sabancı University final exam dates (no summer school, breaks excluded) revealed the real patterns.

![Category Distribution, Duration Histogram, and ECDF](figures/01_categories_and_duration.png)
![Yearly Shorts Share and Session Duration Trends](figures/03_yearly_trends.png)

</details>

<details>
<summary><strong>Full Hypothesis Tests & NLP Semantic Coherence (Notebooks 03 and 04)</strong></summary>

![Group Comparisons](figures/02_group_comparisons.png)
![TF-IDF Semantic Coherence](figures/05_semantic_drift_nlp.png)

| Test | Comparison | Method | Group 1 (Mean / Med) | Group 2 (Mean / Med) | Effect ($d$ or $V$) | $p$-value (Welch / $\chi^2$) | $p$-value (MW-U) | Decision ($\alpha=0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **H1a** | Passive vs. Search: Duration (min) | Welch $t$ / MW-U | 30.70 / 21.22 | 22.42 / 9.35 | -0.287 | $7.79 \times 10^{-8}$ | $1.25 \times 10^{-12}$ | **Reject $H_0$** |
| **H1b** | Passive vs. Search: Video count | Welch $t$ / MW-U | 11.09 / 4.00 | 5.59 / 2.00 | -0.354 | $7.04 \times 10^{-16}$ | $5.32 \times 10^{-14}$ | **Reject $H_0$** |
| **H1c** | Passive vs. Search: Category switches | Welch $t$ / MW-U | 4.04 / 1.00 | 1.67 / 0.00 | -0.326 | $6.93 \times 10^{-15}$ | $1.15 \times 10^{-9}$ | **Reject $H_0$** |
| **H2a** | Day vs. Late Night: Duration (min) | Welch $t$ / MW-U | 29.08 / 19.01 | 35.92 / 32.12 | +0.231 | $6.51 \times 10^{-5}$ | $5.35 \times 10^{-6}$ | **Reject $H_0$** |
| **H2b** | Day vs. Late Night: Video count | Welch $t$ / MW-U | 10.87 / 3.00 | 6.70 / 2.00 | -0.259 | $1.84 \times 10^{-7}$ | $3.37 \times 10^{-8}$ | **Reject $H_0$** |
| **H2c** | Day vs. Late Night: Shorts ratio | Welch $t$ / MW-U | 0.36 / 0.00 | 0.18 / 0.00 | -0.483 | $8.00 \times 10^{-19}$ | $6.09 \times 10^{-14}$ | **Reject $H_0$** |
| **H3a** | Normal Sem. vs. Final Exam: Duration (min) | Welch $t$ / MW-U | 33.94 / 27.98 | 38.90 / 38.98 | +0.177 | $2.74 \times 10^{-2}$ | $1.10 \times 10^{-2}$ | **Reject $H_0$** |
| **H3b** | Normal Sem. vs. Final Exam: Video count | Welch $t$ / MW-U | 9.55 / 2.00 | 9.25 / 4.00 | -0.019 | $7.96 \times 10^{-1}$ | $6.46 \times 10^{-2}$ | Fail to reject |
| **H4a** | Final Exam $\times$ Late Night (Active Sem.) | Chi-Square | n/a | n/a | 0.038 | $1.71 \times 10^{-1}$ | n/a | Fail to reject ($n_{\text{final}}=182$) |
| **H5** | Search Entry $\times$ "Binge" Session | Chi-Square | n/a | n/a | 0.137 | $1.16 \times 10^{-15}$ | n/a | **Reject $H_0$** |
| **H6** | Time Slot $\times$ First Macro Category | Chi-Square | n/a | n/a | 0.061 | $4.90 \times 10^{-5}$ | n/a | **Reject $H_0$** |

</details>

<details>
<summary><strong>Machine Learning Archetypes & Model Performance (Notebook 05)</strong></summary>

* **K-Means ($k=4$, Silhouette = 0.414; 2D PCA = 63.8% variance):**

| Cluster | Persona | Sessions | Median Dur. | Avg. Videos | Shorts | Cat. Switches | Search Rate | Cosine Sim. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Algorithmic Shorts Marathon** | 771 | 20.6 min | 33.2 | 69% | 14.4 | 4% | 0.03 |
| **1** | **Daytime Long-Form Focus** | 1,682 | 36.4 min | 3.7 | 2% | 0.5 | 12% | 0.20 |
| **2** | **Quick Shorts Snack** | 658 | 1.9 min | 3.8 | 87% | 1.2 | 14% | 0.04 |
| **3** | **Late-Night Deep Diver** *(100% night)* | 328 | 32.1 min | 4.9 | 16% | 0.9 | 19% | 0.24 |

* **Zero-Leakage Start-of-Session Models (12 features known at second 0):**
  * **KNN ($k=15$):** Accuracy **0.642**, F1 **0.617**, **ROC-AUC 0.689**
  * **Logistic Regression:** Accuracy **0.619**, F1 **0.559**, **ROC-AUC 0.670** *(live in the [Interactive Simulator](https://berkaykus-cloud.github.io/dsa210-erdal-berkay-kus/#simulator))*
  * **Linear Regression (`est_watch_min`):** RMSE **25.22 min**, **$R^2$ = 0.283**
* **Causal Duration Drop:** Raw **-8.28 min** → PSM **-7.80 min** / IPW **-5.80 min**

![K-Means and PCA Clusters](figures/06_kmeans_pca_clusters.png)
![Supervised ML Results](figures/07_supervised_ml_results.png)

</details>

---

## Takeaways & Next Step

* **Skip the Homepage:** Direct search or subscriptions cut Learning to Entertainment drift in half and reduce "binge" risk by 16 to 19 percentage points.
* **Manage Daytime Autopilot:** Scattered scrolling happens in daytime passive Shorts runs, not late-night deep dives.
* **Time-Box Final Week Breaks:** Final exam weeks add +11 median minutes per session; hard break timers prevent spillover.
* **Limitations & 30-Day N-of-1 RCT:** Observational matching cannot see hidden states like fatigue or mood. The next step is a 30-day self-experiment alternating days with a homepage-hiding extension (search-only) versus the default feed.

---

## Repository Map & Privacy

```text
dsa210-erdal-berkay-kus/
├── index.html                        # Interactive web story & Live "Binge" Simulator
├── 01_data_exploration.ipynb         # Takeout cleaning & YouTube Data API v3 enrichment
├── 02_feature_engineering.ipynb      # Sessionization, search matching & exact exam calendar
├── 03_eda_and_hypothesis_tests.ipynb # OO-API figures & Welch / MW-U / Chi-Square tests
├── 04_markov_and_nlp_drift.ipynb     # Markov transition matrices & TF-IDF coherence
├── 05_ml_and_causal_inference.ipynb  # K-Means/PCA, LogReg/KNN/LinReg & PSM/IPW
├── figures/                          # High-resolution English figures (01 to 08)
└── README.md                         # Executive showcase & expandable technical index
```

> **Privacy:** Raw Google Takeout JSON logs, personal search queries, intermediate `.parquet` files, and API keys are intentionally excluded. To reproduce on your own data, export `watch-history.json` and `search-history.json` from Google Takeout and run notebooks `01` through `05` sequentially in Google Colab.
