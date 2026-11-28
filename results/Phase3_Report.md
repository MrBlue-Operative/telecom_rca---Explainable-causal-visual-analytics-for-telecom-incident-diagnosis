# Phase 3 - Research Implementation and Experimental Evaluation
**Explainable and Causal Visual Analytics for Proactive Telecom Network Incident Diagnosis**
Muhammad Hasaan (24i-2590) | Arsum Ullah (24i-2535) | Data Analysis & Visualization, FAST-NUCES

> Auto-generated from `results/` (3 seeds). Numbers are mean +/- sd over 3 independently regenerated datasets unless stated. All findings come from a **controlled, simulated stratum** (Milestone 2, Step 2). Replace the [TODO] items before submission.

## 1. Introduction and methodology recap
Milestone 2 proposed a 12-step workflow for diagnosing telecom incidents from synchronized KPIs, alarms/logs and topology, with calibrated uncertainty, abstention, evidence-linked explanations and time/topology-disjoint evaluation. It identified five gaps: (1) external validity/reproducibility, (2) causal claims without intervention validation, (3) unevaluated explanations, (4) fragmented detection/localization/utility evaluation, (5) missing reproducibility controls for LLM components.

**Refinements made during implementation (document of changes to the original methodology).**
- *Data source:* operational data were unavailable, so a self-contained, GNPy-inspired optical-transport simulator replaces GNPy/GAIA (no private data; runs offline in seconds). GNPy itself was not run; the simulator generates per-node KPIs (rx power, OSNR, log pre-FEC BER, laser bias), vendor-specific text logs, topologies and the true propagation tree. This is a deliberate trade-off: full control and ground truth at the price of realism.
- *Ranking model:* the Step-6 'graph-temporal path scoring' is realised as a two-stage stack: (i) node anomaly model (logistic regression, out-of-fold on train), (ii) topology-constrained causal edge model (logistic regression on lag, amplitude-ratio, lagged cross-correlation and Granger-gain evidence) feeding causal-support features into a gradient-boosted node ranker, softmax-normalised per window and temperature-calibrated.
- *Abstention rule:* abstain when calibrated top-1 confidence < tau (tuned on validation for >=90% selective Top-1) or when the top-2 margin < 0.05.
- *Not implemented:* real-LLM runs by default, intervention validation on real data, bootstrap/paired significance tests (repeated seeds used instead), blinded operator study, temporal-encoder ablation and causal-only baseline (e) from Step 7.
- *Instructor feedback:* [TODO: insert the feedback received in class and where it was addressed].

## 2. Dataset, preprocessing and experimental setup
**Provenance.** `telecom_rca/simulator.py`; seed-controlled. Six topologies (ring + chords): four 10-13-node *seen* topologies (vendor-A log wording) and two *unseen* topologies (16 nodes vendor A; 18 nodes vendor B wording). 200 windows per topology (~60% incidents), 30 one-minute steps; the first 8 steps are pre-onset baseline.
**Fault classes.** fiber_attenuation, edfa_noise, connector_loss, laser_drift, gain_flap; root effects propagate up to 2 hops with random per-hop gain (0.7-1.7, so a downstream node can show a larger deviation than the root), 1-2 minute delays, severity 0.4-1.0. Nuisances: AR(1) KPI noise, per-node nominal offsets, benign co-drift on 2-3 mutually non-adjacent nodes (40%/30% of normal/incident windows), benign config/fan/NTP logs, spurious decoy alarms (30%), silent roots (root alarms emitted with probability 0.6 x class rate).
**Splits** (`results/split_manifest_seed0.csv`): chronological on seen topologies (first 60% of time = train, next 15% = validation, last 25% = *test_chrono*); all windows of the two unseen topologies = *test_topo* (topology-disjoint). Windows: {'train': 480, 'val': 120, 'test_chrono': 200, 'test_topo': 400}; incidents: {'train': 291, 'val': 73, 'test_chrono': 108, 'test_topo': 252}. One window = one incident, so no incident is split across sets.
**Preprocessing / leakage control.** Per-window baseline subtraction on the first 8 steps; KPI noise scale, text TF-IDF/SVD (5-d) vocabulary and all feature scalers fit on *train only*; missing values forward-filled (no future data); numeric masking of log lines (Drain-style template parsing); thresholds, temperature and tau tuned on validation only; test frozen. Ground-truth labels are never used as features.
**Features.** Per node: baseline-normalised shift and peak per KPI, onset time and lag to the earliest onset, log semantic embedding (summed 5-d SVD embeddings + log event count), topology features (degree, neighbour-aggregated anomaly), causal-support features (downstream/upstream causal mass).

## 3. Proposed architecture implementation
1. **Temporal anomaly encoder.** Node-level vector x_i (shifts, peaks, onset, log embedding); a_i = sigmoid(w^T x~_i) with x~ standardised on train; labels = nodes affected in the simulation; out-of-fold predictions feed downstream stages to avoid optimistic stacking.
2. **Topology-constrained causal discovery.** Candidate directed edges E = {(u,v): A_uv = 1, a_u, a_v > 0.2} (topology constraint). Evidence f_uv = [lag, log amplitude ratio, max-lag xcorr(u->v) - xcorr(v->u), Granger gain(u->v) - gain(v->u), a_u, a_v, a_u a_v]; W_uv = P(u causes v) from a logistic model trained against the true direct propagation edge. Support features: d1 = W a, up_i = max_p W_pi a_p, d2 = W d1, d1 - up.
3. **Ranking and calibration.** Gradient-boosted node classifier gives logits l_i; root distribution p = softmax(l/T) with T chosen by NLL on validation incidents (T = 0.95 for seed 0). Confidence c = max p.
4. **Abstention.** abstain <=> c < tau (tau = 0.36, seed 0) or p(1) - p(2) < 0.05; escalated cases are reported separately (coverage, selective Top-1).
5. **Detection head.** Logistic regression on window aggregates (max/top-3 anomaly, #anomalous nodes, log volume, largest anomalous connected component, adjacency fraction, strongest causal edge); threshold = best validation F1.
6. **Grounded explainer.** Evidence packet = top-3 candidates (KPI shifts, onset, alarms), strongest causal chain, counter-evidence, confidence, abstain flag. A backend (template / Ollama / Anthropic API) must begin with 'Most likely root cause: <node>'; a verifier rejects any other node or an unsupported root and falls back to the template; scores are never passed back from text.

## 4. Baseline evaluation and literature comparison
Baselines (same windows, same splits): **B-a1** rule/threshold on normalised KPI shift; **B-a2** Random Forest on flat window statistics; **B-b** temporal-only (no topology/causal); **B-c** topology graph without causal discovery. Localization metrics are computed on incident windows (oracle detection); *E2E_Top1* additionally requires the detector to fire.

### 4.1 Topology-disjoint test (unseen topologies) - detection
| Model | Precision | Recall | F1 | PR_AUC | FPR |
|---|---|---|---|---|---|
| B-a1 Rule/threshold | 0.788 +/- 0.041 | 0.948 +/- 0.047 | 0.859 +/- 0.019 | 0.947 +/- 0.011 | 0.398 +/- 0.126 |
| B-a2 Random Forest | 0.945 +/- 0.019 | 0.936 +/- 0.029 | 0.940 +/- 0.009 | 0.990 +/- 0.001 | 0.086 +/- 0.043 |
| B-b Temporal-only | 0.948 +/- 0.050 | 0.976 +/- 0.018 | 0.961 +/- 0.017 | 0.997 +/- 0.001 | 0.093 +/- 0.096 |
| B-c Graph, no causal | 0.948 +/- 0.050 | 0.976 +/- 0.018 | 0.961 +/- 0.017 | 0.997 +/- 0.001 | 0.093 +/- 0.096 |
| Proposed (full) | 0.985 +/- 0.019 | 0.968 +/- 0.006 | 0.976 +/- 0.006 | 0.998 +/- 0.001 | 0.023 +/- 0.029 |

### 4.2 Topology-disjoint test - localization, abstention, latency
| Model | Top1 | Top3 | MRR | E2E_Top1 | Coverage | Sel_Top1 | ECE | Latency_ms |
|---|---|---|---|---|---|---|---|---|
| B-a1 Rule/threshold | 0.253 +/- 0.021 | 0.516 +/- 0.054 | 0.447 +/- 0.026 | 0.232 +/- 0.035 | 1.000 +/- 0.000 | 0.253 +/- 0.021 | 0.273 +/- 0.030 | 0.25 +/- 0.08 |
| B-a2 Random Forest | 0.726 +/- 0.039 | 0.881 +/- 0.039 | 0.818 +/- 0.026 | 0.675 +/- 0.044 | 1.000 +/- 0.000 | 0.726 +/- 0.039 | 0.308 +/- 0.017 | 15.73 +/- 0.40 |
| B-b Temporal-only | 0.851 +/- 0.022 | 0.967 +/- 0.009 | 0.910 +/- 0.015 | 0.832 +/- 0.028 | 0.950 +/- 0.036 | 0.879 +/- 0.039 | 0.062 +/- 0.001 | 1.54 +/- 0.07 |
| B-c Graph, no causal | 0.896 +/- 0.020 | 0.974 +/- 0.016 | 0.938 +/- 0.015 | 0.876 +/- 0.029 | 0.939 +/- 0.054 | 0.934 +/- 0.019 | 0.052 +/- 0.004 | 1.98 +/- 0.14 |
| Proposed (full) | 0.913 +/- 0.015 | 0.982 +/- 0.012 | 0.947 +/- 0.011 | 0.888 +/- 0.019 | 0.966 +/- 0.025 | 0.935 +/- 0.007 | 0.036 +/- 0.011 | 3.21 +/- 0.17 |

### 4.3 Chronological test (seen topologies) - detection
| Model | Precision | Recall | F1 | PR_AUC | FPR |
|---|---|---|---|---|---|
| B-a1 Rule/threshold | 0.781 +/- 0.026 | 0.927 +/- 0.060 | 0.847 +/- 0.038 | 0.931 +/- 0.022 | 0.369 +/- 0.034 |
| B-a2 Random Forest | 0.958 +/- 0.020 | 0.916 +/- 0.026 | 0.936 +/- 0.005 | 0.989 +/- 0.005 | 0.055 +/- 0.019 |
| B-b Temporal-only | 0.953 +/- 0.052 | 0.973 +/- 0.034 | 0.962 +/- 0.021 | 0.997 +/- 0.003 | 0.064 +/- 0.067 |
| B-c Graph, no causal | 0.953 +/- 0.052 | 0.973 +/- 0.034 | 0.962 +/- 0.021 | 0.997 +/- 0.003 | 0.064 +/- 0.067 |
| Proposed (full) | 0.986 +/- 0.004 | 0.972 +/- 0.019 | 0.979 +/- 0.011 | 0.998 +/- 0.003 | 0.021 +/- 0.009 |

### 4.4 Chronological test - localization, abstention, latency
| Model | Top1 | Top3 | MRR | E2E_Top1 | Coverage | Sel_Top1 | ECE | Latency_ms |
|---|---|---|---|---|---|---|---|---|
| B-a1 Rule/threshold | 0.275 +/- 0.008 | 0.558 +/- 0.034 | 0.474 +/- 0.007 | 0.250 +/- 0.024 | 1.000 +/- 0.000 | 0.275 +/- 0.008 | 0.265 +/- 0.050 | 0.17 +/- 0.01 |
| B-a2 Random Forest | 0.728 +/- 0.066 | 0.886 +/- 0.038 | 0.818 +/- 0.047 | 0.675 +/- 0.060 | 1.000 +/- 0.000 | 0.728 +/- 0.066 | 0.246 +/- 0.042 | 15.61 +/- 0.32 |
| B-b Temporal-only | 0.860 +/- 0.039 | 0.967 +/- 0.013 | 0.915 +/- 0.025 | 0.846 +/- 0.046 | 0.986 +/- 0.017 | 0.872 +/- 0.031 | 0.058 +/- 0.037 | 1.53 +/- 0.06 |
| B-c Graph, no causal | 0.890 +/- 0.039 | 0.972 +/- 0.011 | 0.935 +/- 0.022 | 0.874 +/- 0.035 | 0.964 +/- 0.016 | 0.909 +/- 0.040 | 0.053 +/- 0.031 | 1.94 +/- 0.12 |
| Proposed (full) | 0.910 +/- 0.029 | 0.983 +/- 0.008 | 0.948 +/- 0.018 | 0.891 +/- 0.033 | 0.989 +/- 0.013 | 0.915 +/- 0.026 | 0.059 +/- 0.021 | 3.05 +/- 0.31 |

![Baseline comparison](figures/fig1_baseline_comparison.png)
![Confusion](figures/fig3_confusion_matrix.png)
![Calibration and risk-coverage](figures/fig4_calibration_abstention.png)
![Latency](figures/fig6_latency.png)

### 4.5 Contextual comparison with Milestone 2 papers
| Work (Milestone 2 ref.) | Task / data | Reported result (author-reported) | Why it is NOT directly comparable to this study |
|---|---|---|---|
| MT-GPL [3] | GNPy-simulated optical OPM/topology; 6-node (7,000 samples) and 17-node (20,800) sets; node localization + device fault reasoning | ~0.99 accuracy (6-node); 0.944 / 0.999 task accuracy (17-node) | Per-sample classification with a random 80:10:10 split; topology-disjoint testing unclear; accuracy only. Our unit is an *incident window*, our metrics are ranking-based and we test on unseen topologies. |
| Hy-LIFT [5] | Private carrier 5G logs (~100 gNodeBs, 8,000 sequences, 5 fault classes) | ~89.2% accuracy, 0.89 macro-F1 | Fault *classification*, no cross-entity RCA (authors state this); private data; our fault-type recognition (Fig. 3) is only a secondary output. |
| MAIA [7] | Sock Shop microservices testbed, Chaos Mesh injections, Llama-3 8B | Detection recall 1.00 / 0.83 / 0.71 depending on scenario; Bayesian RCA shown by example | Different domain (microservices), scenario-level detection metrics, no aggregate localization metric. |
| TCN-VAE [8] | Microservice metrics (dataset identity needs reconciliation per M2) | 95.4% accuracy, 93.8% F1, 87.6% localization precision (prose; tables blank) | Unaudited numbers; adjacent domain; localization 'precision' is not Top-k accuracy/MRR. |
| **This study (seed-mean, test_topo)** | Simulated optical transport, 2 unseen topologies, one with a different vendor log vocabulary | F1 0.976; Top-1 0.913; Top-3 0.982; MRR 0.947 (oracle detection); Top-1 among answered 0.935 at 97% coverage | Simulated stratum only; headline values must not be ranked against the rows above. |

## 5. Ablation studies and robustness
Ablations remove one component at a time from the proposed model (ablation 4, raw-log vs grounded explanation, is in Sec. 6/Gap 3). Calibration does not change ranking, so its effect appears in ECE and abstention, not Top-1.
| Test set | Metric | Ablated component | Delta vs. full (x100, mean +/- sd) | seeds where ablation is worse |
|---|---|---|---|---|
| test_chrono | Top1 | (1) No causal discovery (= baseline B-c) | -2.03 +/- 3.95 | 2/3 |
| test_chrono | Top1 | (2) No topology constraint (complete candidate graph) | -3.26 +/- 2.91 | 3/3 |
| test_chrono | Top1 | (3a) No log features | -11.68 +/- 3.39 | 3/3 |
| test_chrono | Top1 | (3b) Log template IDs only (no text semantics) | +1.95 +/- 0.89 | 0/3 |
| test_chrono | Top1 | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_chrono | MRR | (1) No causal discovery (= baseline B-c) | -1.29 +/- 2.17 | 2/3 |
| test_chrono | MRR | (2) No topology constraint (complete candidate graph) | -2.05 +/- 1.50 | 3/3 |
| test_chrono | MRR | (3a) No log features | -7.36 +/- 2.20 | 3/3 |
| test_chrono | MRR | (3b) Log template IDs only (no text semantics) | +0.91 +/- 0.57 | 0/3 |
| test_chrono | MRR | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_chrono | F1 | (1) No causal discovery (= baseline B-c) | -1.72 +/- 2.26 | 2/3 |
| test_chrono | F1 | (2) No topology constraint (complete candidate graph) | -0.16 +/- 0.47 | 2/3 |
| test_chrono | F1 | (3a) No log features | -1.49 +/- 1.14 | 3/3 |
| test_chrono | F1 | (3b) Log template IDs only (no text semantics) | +0.05 +/- 0.07 | 0/3 |
| test_chrono | F1 | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_chrono | ECE | (1) No causal discovery (= baseline B-c) | -0.65 +/- 2.67 | 2/3 |
| test_chrono | ECE | (2) No topology constraint (complete candidate graph) | -0.03 +/- 3.22 | 2/3 |
| test_chrono | ECE | (3a) No log features | +1.83 +/- 5.24 | 2/3 |
| test_chrono | ECE | (3b) Log template IDs only (no text semantics) | -2.00 +/- 2.61 | 2/3 |
| test_chrono | ECE | (5) No temperature calibration | +0.79 +/- 0.18 | 0/3 |
| test_topo | Top1 | (1) No causal discovery (= baseline B-c) | -1.68 +/- 0.91 | 3/3 |
| test_topo | Top1 | (2) No topology constraint (complete candidate graph) | -3.10 +/- 2.42 | 3/3 |
| test_topo | Top1 | (3a) No log features | -9.69 +/- 1.54 | 3/3 |
| test_topo | Top1 | (3b) Log template IDs only (no text semantics) | -4.50 +/- 1.97 | 3/3 |
| test_topo | Top1 | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_topo | MRR | (1) No causal discovery (= baseline B-c) | -0.92 +/- 0.61 | 3/3 |
| test_topo | MRR | (2) No topology constraint (complete candidate graph) | -1.98 +/- 1.18 | 3/3 |
| test_topo | MRR | (3a) No log features | -6.43 +/- 0.74 | 3/3 |
| test_topo | MRR | (3b) Log template IDs only (no text semantics) | -3.19 +/- 1.04 | 3/3 |
| test_topo | MRR | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_topo | F1 | (1) No causal discovery (= baseline B-c) | -1.55 +/- 1.82 | 3/3 |
| test_topo | F1 | (2) No topology constraint (complete candidate graph) | +0.08 +/- 0.61 | 1/3 |
| test_topo | F1 | (3a) No log features | -1.40 +/- 0.08 | 3/3 |
| test_topo | F1 | (3b) Log template IDs only (no text semantics) | -0.81 +/- 0.94 | 2/3 |
| test_topo | F1 | (5) No temperature calibration | +0.00 +/- 0.00 | 0/3 |
| test_topo | ECE | (1) No causal discovery (= baseline B-c) | +1.65 +/- 0.82 | 0/3 |
| test_topo | ECE | (2) No topology constraint (complete candidate graph) | +0.96 +/- 0.67 | 0/3 |
| test_topo | ECE | (3a) No log features | +2.25 +/- 1.84 | 0/3 |
| test_topo | ECE | (3b) Log template IDs only (no text semantics) | +1.78 +/- 0.50 | 0/3 |
| test_topo | ECE | (5) No temperature calibration | +1.23 +/- 0.34 | 0/3 |
![Ablation drops](figures/fig2_ablation_drops.png)

**Reading the table (topology-disjoint test).** Removing causal discovery lowered Top-1 by 1.68 pp and detection F1 by 1.55 pp; removing topology constraints lowered Top-1 by 3.10 pp; removing log features lowered Top-1 by 9.69 pp, while keeping only template IDs (no semantic embedding) lowered it by 4.50 pp - the unseen vendor-B wording is where the semantic embedding should matter; skipping calibration changed ECE by +1.23 pp. Temporal-only differs from the proposed model by -6.24 pp Top-1. Differences of one to two points are within seed-to-seed spread (see sd) and should not be over-interpreted with 3 seeds.

### Robustness (seed 0, 300 mixed test windows, perturbation applied at inference only)

**kpi_noise** (Top-1)

|   level |   B-b Temporal-only |   B-c Graph, no causal |   Proposed (full) |
|--------:|--------------------:|-----------------------:|------------------:|
|     0   |               0.868 |                  0.899 |             0.915 |
|     0.5 |               0.884 |                  0.894 |             0.894 |
|     1   |               0.841 |                  0.852 |             0.873 |
|     2   |               0.709 |                  0.73  |             0.767 |

**kpi_missing** (Top-1)

|   level |   B-b Temporal-only |   B-c Graph, no causal |   Proposed (full) |
|--------:|--------------------:|-----------------------:|------------------:|
|     0   |               0.868 |                  0.899 |             0.915 |
|     0.1 |               0.857 |                  0.878 |             0.899 |
|     0.3 |               0.831 |                  0.852 |             0.889 |
|     0.5 |               0.799 |                  0.841 |             0.836 |

**log_drop** (Top-1)

|   level |   B-b Temporal-only |   B-c Graph, no causal |   Proposed (full) |
|--------:|--------------------:|-----------------------:|------------------:|
|     0   |               0.868 |                  0.899 |             0.915 |
|     0.3 |               0.825 |                  0.862 |             0.884 |
|     0.6 |               0.735 |                  0.783 |             0.815 |
|     1   |               0.646 |                  0.709 |             0.778 |

**node_outage** (Top-1)

|   level |   B-b Temporal-only |   B-c Graph, no causal |   Proposed (full) |
|--------:|--------------------:|-----------------------:|------------------:|
|    0    |               0.868 |                  0.899 |             0.915 |
|    0.1  |               0.825 |                  0.857 |             0.857 |
|    0.25 |               0.772 |                  0.788 |             0.794 |
|    0.4  |               0.667 |                  0.677 |             0.677 |

![Robustness](figures/fig5_robustness.png)

## 6. Visual analytics workspace and case studies
The Streamlit workspace (`streamlit run app.py`) shows (a) a synchronized KPI/alarm timeline, (b) the observed topology with inferred causal edges as red arrows, (c) calibrated confidence, counter-evidence and abstention status, (d) the evidence-linked explanation with an audit trail (evidence JSON, SHA-256, verifier output) and an operator-feedback log. [TODO: insert 2-3 screenshots of the running dashboard here.] The figures below are static renderings of the same views.

### Case1 True Positive (window 155)

![case1_true_positive](figures/case1_true_positive.png)

*Evidence packet summary:* top candidates [('N09', 0.97), ('N07', 0.025), ('N10', 0.003)]; causal path [('N09->N11', 0.75), ('N11->N12', 0.43)]; counter-evidence: ['no alarm/log evidence at N09']; confidence 0.97; abstain = False.

### Case2 Abstention (window 872)

![case2_abstention](figures/case2_abstention.png)

*Evidence packet summary:* top candidates [('N13', 0.507), ('N10', 0.481), ('N08', 0.006)]; causal path none above threshold; counter-evidence: ['larger KPI deviation observed at N10 than at N13', 'runner-up N10 is close (margin 0.03)']; confidence 0.507; abstain = True.

### Case3 Overconfident Error (window 196)

![case3_overconfident_error](figures/case3_overconfident_error.png)

*Evidence packet summary:* top candidates [('N09', 0.985), ('N10', 0.012), ('N05', 0.002)]; causal path [('N09->N11', 0.58), ('N11->N10', 0.66), ('N10->N06', 0.9), ('N06->N05', 0.35)]; counter-evidence: ['N08 may be an upstream cause of N09 (edge weight 0.54)', 'N11 may be an upstream cause of N09 (edge weight 0.32)', 'larger KPI deviation observed at N06, N07, N08 than at N09']; confidence 0.985; abstain = False.

## 7. Discussion, limitations and conclusion

**Gap 1 - external validity & reproducibility.** The full pipeline (generator, split manifest, config, seeds, code) is public in this repository and every result is tagged *simulated*. Unseen-topology Top-1 is 0.913 versus 0.910 on the chronological test, so the model transferred across topology (including a vendor wording shift) at essentially the same accuracy *within this simulator*. This does **not** show field transfer: the simulator's propagation physics, noise model and log vocabulary were written by us, and the same generator produced train and test. Gap 1 is therefore addressed methodologically (protocol, manifests, strata) but not empirically for operational data.

**Gap 2 - causal claims without intervention validation.** Because the simulator exposes the true propagation tree (an intervention-style ground truth that operational data lack), causal-edge claims can be scored. In the explanation audit, 93 of 126 causal-path edges stated by the grounded explainer matched true parent->child propagation (74%). Adding the learned causal layer changed Top-1 by +1.68 pp (sd 0.91) and detection F1 by +1.55 pp relative to the topology-only graph model; the clearest benefit is on false alarms (FPR +6.94 pp for the no-causal variant). With only 3 seeds and a gain of this size on Top-1, we regard the *localization* benefit of causal discovery as suggestive rather than established. Edges remain hypotheses: nothing here validates them on real interventions.

**Gap 3 - explanation evaluation.** We evaluated explanations against ground truth rather than by fluency. The grounded explainer names the model's top-1 node by construction (0% disagreement with the model, enforced by the verifier), and its stated root was correct in 95% of the 60 audited incidents (this equals the model's Top-1 on that subset). The raw-log reader proxy named the right root in 48%, contradicted the model's own top-1 in 52% of cases, and mentioned an unaffected node 0.30 times per explanation versus 0.22 for the grounded text. **Caveat:** the raw-log reader is a deterministic keyword proxy, and the grounded run used the template backend (`llm_backend = template`), so this measures the effect of structured grounding, not the behaviour of any specific LLM. Re-run with `--llm ollama` or `--llm anthropic` to obtain real-LLM numbers (the verifier and audit hash are already wired). No operator-usefulness study was done.

**Gap 4 - fragmented evaluation.** One incident-level protocol reports detection (P/R/F1/PR-AUC, FPR), localization (Top-1/3, MRR, end-to-end Top-1 including missed detections), calibration (ECE, risk-coverage), abstention (coverage 97%, selective Top-1 0.935) and latency (3.2 ms/window) in the same tables. On unseen topologies the false-alarm rate fell from 0.093 (temporal-only) to 0.023 (proposed); the topology-only B-c detector behaves like temporal-only (0.093), so in this simulator the false-alarm reduction comes from the causal evidence in the detection head, not from topology aggregates alone. Time-to-diagnosis and cost of false alarms in a real NOC were not measured.

**Gap 5 - LLM reproducibility controls.** The LLM sees only a JSON evidence packet; each explanation stores backend, verifier result, prompt length and a SHA-256 of the packet; temperature is 0; a verifier rejects unsupported nodes or a different root and falls back to the template. Because the default run uses the template backend, model/version sensitivity of a real LLM remains untested.

**Strengths.** A single reproducible incident-level protocol; evidence-linked explanations that cannot contradict the ranker; abstention that trades a small coverage loss for higher selective accuracy; graceful degradation under noise, gaps and log loss (Sec. 5).
**Limitations.** (i) Everything is simulated by the same generator that defines the faults, so the causal and log components are partly tested against our own assumptions (e.g., co-drift distractors sit on non-adjacent nodes, which favours topology constraints). (ii) Small test sets (~252 and 108 incidents), 3 seeds, no significance tests or confidence intervals. (iii) No real LLM was evaluated by default. (iv) The raw-log comparison uses a deterministic proxy. (v) Several Milestone 2 Step 7/11 items were not implemented (temporal-encoder ablation, causal-only baseline, unseen-fault tests, operator study). (vi) Literature comparisons are contextual only.
**Conclusion.** Within the simulator, combining temporal, topological and causal evidence with calibration and abstention improved false-alarm control and, modestly, localization over matched baselines; log semantics produced the largest localization effect; the grounded explanation layer removed contradictions with the model by construction. Whether these gains survive operational data, real LLMs and operator studies is the open work for the final phase.

## Reproduction
`pip install -r requirements.txt && python run_pipeline.py --seeds 3 && python make_figures.py && python make_report.py && streamlit run app.py`
