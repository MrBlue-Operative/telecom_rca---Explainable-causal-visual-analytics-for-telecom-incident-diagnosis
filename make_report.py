"""Builds results/Phase3_Report.md from the experiment outputs (numbers are filled automatically).
Usage: python make_report.py --out results      (edit the [TODO] blocks, then export to Word/PDF)"""
import argparse, json, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args(); o = a.out
m = pd.read_csv(f"{o}/metrics_all_seeds.csv"); rob = pd.read_csv(f"{o}/robustness_seed0.csv"); ex = pd.read_csv(f"{o}/explanation_eval_seed0.csv")
cfg = json.load(open(f"{o}/run_config_seed0.json")); cases = json.load(open(f"{o}/case_studies.json")); ns = m.seed.nunique()
BASE = ["B-a1 Rule/threshold", "B-a2 Random Forest", "B-b Temporal-only", "B-c Graph, no causal", "Proposed (full)"]
ABL = ["Proposed (full)", "B-c Graph, no causal", "Abl: no topology constr.", "Abl: no log semantics", "Abl: log IDs (no semantics)", "Abl: no calibration"]
ABLN = {"B-c Graph, no causal": "(1) No causal discovery (= baseline B-c)", "Abl: no topology constr.": "(2) No topology constraint (complete candidate graph)", "Abl: no log semantics": "(3a) No log features",
        "Abl: log IDs (no semantics)": "(3b) Log template IDs only (no text semantics)", "Abl: no calibration": "(5) No temperature calibration", "Proposed (full)": "Proposed (full)"}


def pm(g, k, d=3): return f"{g[k]['mean']:.{d}f} +/- {g[k]['std']:.{d}f}"
def table(test, models, cols, names=None):
    g = m[m.test == test].groupby("model")[cols].agg(["mean", "std"]); g = g.fillna(0)
    head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    return head + "\n".join(f"| {(names or {}).get(b, b)} | " + " | ".join(pm(g.loc[b], c, 2 if c == "Latency_ms" else 3) for c in cols) + " |" for b in models) + "\n"
def val(model, test, k): return m[(m.model == model) & (m.test == test)][k].mean()
def delta(model, test, k, ref="Proposed (full)"):
    d = m[(m.model == model) & (m.test == test)].set_index("seed")[k] - m[(m.model == ref) & (m.test == test)].set_index("seed")[k]; return d.mean(), d.std(), int((d < 0).sum())
def word(d): return "lowered" if d < -1e-9 else "raised" if d > 1e-9 else "left unchanged"

DET = ["Precision", "Recall", "F1", "PR_AUC", "FPR"]; LOC = ["Top1", "Top3", "MRR", "E2E_Top1"]; UNC = ["Coverage", "Sel_Top1", "ECE", "Latency_ms"]
P, TP = "Proposed (full)", "test_topo"
abl_rows = []
for t in ("test_chrono", "test_topo"):
    for k in ("Top1", "MRR", "F1", "ECE"):
        for ab in ABL[1:]:
            mu, sd, nl = delta(ab, t, k); abl_rows.append(f"| {t} | {k} | {ABLN[ab]} | {mu*100:+.2f} +/- {sd*100:.2f} | {nl}/{ns} |")
abl_tbl = "| Test set | Metric | Ablated component | Delta vs. full (x100, mean +/- sd) | seeds where ablation is worse |\n|---|---|---|---|---|\n" + "\n".join(abl_rows)
rob_tbl = ""
for k, d in rob.groupby("kind", sort=False):
    pv = d.pivot(index="level", columns="model", values="Top1").round(3); rob_tbl += f"\n**{k}** (Top-1)\n\n" + pv.to_markdown() + "\n"
g_ex = ex.groupby("kind").agg(root_correct=("root_correct", "mean"), edge_claims=("edge_claims", "sum"), edge_correct=("edge_correct", "sum"), unaff=("unaffected_nodes_mentioned", "mean"), differs=("differs_from_model_top1", "mean"), n=("root_correct", "size"))
gr, rw = g_ex.loc["grounded"], g_ex.loc["raw-log"]
casetxt = ""
for k, c in cases.items():
    e = c["evidence"]; casetxt += f"\n### {k.replace('_', ' ').title()} (window {c['window']})\n\n![{k}](figures/{k}.png)\n\n*Evidence packet summary:* top candidates {[(x['node'], x['prob']) for x in e['top_candidates']]}; causal path {[(p['src'] + '->' + p['dst'], p['weight']) for p in e['causal_path']] or 'none above threshold'}; counter-evidence: {e['counter_evidence'] or 'none'}; confidence {e['confidence']}; abstain = {e['abstain']}.\n"

lit = """| Work (Milestone 2 ref.) | Task / data | Reported result (author-reported) | Why it is NOT directly comparable to this study |
|---|---|---|---|
| MT-GPL [3] | GNPy-simulated optical OPM/topology; 6-node (7,000 samples) and 17-node (20,800) sets; node localization + device fault reasoning | ~0.99 accuracy (6-node); 0.944 / 0.999 task accuracy (17-node) | Per-sample classification with a random 80:10:10 split; topology-disjoint testing unclear; accuracy only. Our unit is an *incident window*, our metrics are ranking-based and we test on unseen topologies. |
| Hy-LIFT [5] | Private carrier 5G logs (~100 gNodeBs, 8,000 sequences, 5 fault classes) | ~89.2% accuracy, 0.89 macro-F1 | Fault *classification*, no cross-entity RCA (authors state this); private data; our fault-type recognition (Fig. 3) is only a secondary output. |
| MAIA [7] | Sock Shop microservices testbed, Chaos Mesh injections, Llama-3 8B | Detection recall 1.00 / 0.83 / 0.71 depending on scenario; Bayesian RCA shown by example | Different domain (microservices), scenario-level detection metrics, no aggregate localization metric. |
| TCN-VAE [8] | Microservice metrics (dataset identity needs reconciliation per M2) | 95.4% accuracy, 93.8% F1, 87.6% localization precision (prose; tables blank) | Unaudited numbers; adjacent domain; localization 'precision' is not Top-k accuracy/MRR. |
| **This study (seed-mean, test_topo)** | Simulated optical transport, 2 unseen topologies, one with a different vendor log vocabulary | F1 {f1:.3f}; Top-1 {t1:.3f}; Top-3 {t3:.3f}; MRR {mrr:.3f} (oracle detection); Top-1 among answered {st:.3f} at {cov:.0%} coverage | Simulated stratum only; headline values must not be ranked against the rows above. |
""".format(f1=val(P, TP, "F1"), t1=val(P, TP, "Top1"), t3=val(P, TP, "Top3"), mrr=val(P, TP, "MRR"), st=val(P, TP, "Sel_Top1"), cov=val(P, TP, "Coverage"))

cB = delta("B-c Graph, no causal", TP, "Top1"); cBf = delta("B-c Graph, no causal", TP, "F1"); cBfpr = delta("B-c Graph, no causal", TP, "FPR")
nT = delta("Abl: no topology constr.", TP, "Top1"); nL = delta("Abl: no log semantics", TP, "Top1"); nID = delta("Abl: log IDs (no semantics)", TP, "Top1"); nC = delta("Abl: no calibration", TP, "ECE")
tb = delta("B-b Temporal-only", TP, "Top1")
gap = f"""
**Gap 1 - external validity & reproducibility.** The full pipeline (generator, split manifest, config, seeds, code) is public in this repository and every result is tagged *simulated*. Unseen-topology Top-1 is {val(P, TP, 'Top1'):.3f} versus {val(P, 'test_chrono', 'Top1'):.3f} on the chronological test, so the model transferred across topology (including a vendor wording shift) at essentially the same accuracy *within this simulator*. This does **not** show field transfer: the simulator's propagation physics, noise model and log vocabulary were written by us, and the same generator produced train and test. Gap 1 is therefore addressed methodologically (protocol, manifests, strata) but not empirically for operational data.

**Gap 2 - causal claims without intervention validation.** Because the simulator exposes the true propagation tree (an intervention-style ground truth that operational data lack), causal-edge claims can be scored. In the explanation audit, {int(gr.edge_correct)} of {int(gr.edge_claims)} causal-path edges stated by the grounded explainer matched true parent->child propagation ({gr.edge_correct / max(gr.edge_claims, 1):.0%}). Adding the learned causal layer changed Top-1 by {-cB[0]*100:+.2f} pp (sd {cB[1]*100:.2f}) and detection F1 by {-cBf[0]*100:+.2f} pp relative to the topology-only graph model; the clearest benefit is on false alarms (FPR {cBfpr[0]*100:+.2f} pp for the no-causal variant). With only {ns} seeds and a gain of this size on Top-1, we regard the *localization* benefit of causal discovery as suggestive rather than established. Edges remain hypotheses: nothing here validates them on real interventions.

**Gap 3 - explanation evaluation.** We evaluated explanations against ground truth rather than by fluency. The grounded explainer names the model's top-1 node by construction (0% disagreement with the model, enforced by the verifier), and its stated root was correct in {gr.root_correct:.0%} of the {int(gr.n)} audited incidents (this equals the model's Top-1 on that subset). The raw-log reader proxy named the right root in {rw.root_correct:.0%}, contradicted the model's own top-1 in {rw.differs:.0%} of cases, and mentioned an unaffected node {rw.unaff:.2f} times per explanation versus {gr.unaff:.2f} for the grounded text. **Caveat:** the raw-log reader is a deterministic keyword proxy, and the grounded run used the template backend (`llm_backend = {cfg['llm_backend']}`), so this measures the effect of structured grounding, not the behaviour of any specific LLM. Re-run with `--llm ollama` or `--llm anthropic` to obtain real-LLM numbers (the verifier and audit hash are already wired). No operator-usefulness study was done.

**Gap 4 - fragmented evaluation.** One incident-level protocol reports detection (P/R/F1/PR-AUC, FPR), localization (Top-1/3, MRR, end-to-end Top-1 including missed detections), calibration (ECE, risk-coverage), abstention (coverage {val(P, TP, 'Coverage'):.0%}, selective Top-1 {val(P, TP, 'Sel_Top1'):.3f}) and latency ({val(P, TP, 'Latency_ms'):.1f} ms/window) in the same tables. On unseen topologies the false-alarm rate fell from {val('B-b Temporal-only', TP, 'FPR'):.3f} (temporal-only) to {val(P, TP, 'FPR'):.3f} (proposed); the topology-only B-c detector behaves like temporal-only ({val('B-c Graph, no causal', TP, 'FPR'):.3f}), so in this simulator the false-alarm reduction comes from the causal evidence in the detection head, not from topology aggregates alone. Time-to-diagnosis and cost of false alarms in a real NOC were not measured.

**Gap 5 - LLM reproducibility controls.** The LLM sees only a JSON evidence packet; each explanation stores backend, verifier result, prompt length and a SHA-256 of the packet; temperature is 0; a verifier rejects unsupported nodes or a different root and falls back to the template. Because the default run uses the template backend, model/version sensitivity of a real LLM remains untested.
"""

report = f"""# Phase 3 - Research Implementation and Experimental Evaluation
**Explainable and Causal Visual Analytics for Proactive Telecom Network Incident Diagnosis**
Muhammad Hasaan (24i-2590) | Arsum Ullah (24i-2535) | Data Analysis & Visualization, FAST-NUCES

> Auto-generated from `results/` ({ns} seeds). Numbers are mean +/- sd over {ns} independently regenerated datasets unless stated. All findings come from a **controlled, simulated stratum** (Milestone 2, Step 2). Replace the [TODO] items before submission.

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
**Fault classes.** {', '.join(['fiber_attenuation', 'edfa_noise', 'connector_loss', 'laser_drift', 'gain_flap'])}; root effects propagate up to 2 hops with random per-hop gain (0.7-1.7, so a downstream node can show a larger deviation than the root), 1-2 minute delays, severity 0.4-1.0. Nuisances: AR(1) KPI noise, per-node nominal offsets, benign co-drift on 2-3 mutually non-adjacent nodes (40%/30% of normal/incident windows), benign config/fan/NTP logs, spurious decoy alarms (30%), silent roots (root alarms emitted with probability 0.6 x class rate).
**Splits** (`results/split_manifest_seed0.csv`): chronological on seen topologies (first 60% of time = train, next 15% = validation, last 25% = *test_chrono*); all windows of the two unseen topologies = *test_topo* (topology-disjoint). Windows: {cfg['counts']}; incidents: {cfg['incidents']}. One window = one incident, so no incident is split across sets.
**Preprocessing / leakage control.** Per-window baseline subtraction on the first 8 steps; KPI noise scale, text TF-IDF/SVD (5-d) vocabulary and all feature scalers fit on *train only*; missing values forward-filled (no future data); numeric masking of log lines (Drain-style template parsing); thresholds, temperature and tau tuned on validation only; test frozen. Ground-truth labels are never used as features.
**Features.** Per node: baseline-normalised shift and peak per KPI, onset time and lag to the earliest onset, log semantic embedding (summed 5-d SVD embeddings + log event count), topology features (degree, neighbour-aggregated anomaly), causal-support features (downstream/upstream causal mass).

## 3. Proposed architecture implementation
1. **Temporal anomaly encoder.** Node-level vector x_i (shifts, peaks, onset, log embedding); a_i = sigmoid(w^T x~_i) with x~ standardised on train; labels = nodes affected in the simulation; out-of-fold predictions feed downstream stages to avoid optimistic stacking.
2. **Topology-constrained causal discovery.** Candidate directed edges E = {{(u,v): A_uv = 1, a_u, a_v > 0.2}} (topology constraint). Evidence f_uv = [lag, log amplitude ratio, max-lag xcorr(u->v) - xcorr(v->u), Granger gain(u->v) - gain(v->u), a_u, a_v, a_u a_v]; W_uv = P(u causes v) from a logistic model trained against the true direct propagation edge. Support features: d1 = W a, up_i = max_p W_pi a_p, d2 = W d1, d1 - up.
3. **Ranking and calibration.** Gradient-boosted node classifier gives logits l_i; root distribution p = softmax(l/T) with T chosen by NLL on validation incidents (T = {cfg['T']:.2f} for seed 0). Confidence c = max p.
4. **Abstention.** abstain <=> c < tau (tau = {cfg['tau']:.2f}, seed 0) or p(1) - p(2) < 0.05; escalated cases are reported separately (coverage, selective Top-1).
5. **Detection head.** Logistic regression on window aggregates (max/top-3 anomaly, #anomalous nodes, log volume, largest anomalous connected component, adjacency fraction, strongest causal edge); threshold = best validation F1.
6. **Grounded explainer.** Evidence packet = top-3 candidates (KPI shifts, onset, alarms), strongest causal chain, counter-evidence, confidence, abstain flag. A backend (template / Ollama / Anthropic API) must begin with 'Most likely root cause: <node>'; a verifier rejects any other node or an unsupported root and falls back to the template; scores are never passed back from text.

## 4. Baseline evaluation and literature comparison
Baselines (same windows, same splits): **B-a1** rule/threshold on normalised KPI shift; **B-a2** Random Forest on flat window statistics; **B-b** temporal-only (no topology/causal); **B-c** topology graph without causal discovery. Localization metrics are computed on incident windows (oracle detection); *E2E_Top1* additionally requires the detector to fire.

### 4.1 Topology-disjoint test (unseen topologies) - detection
{table('test_topo', BASE, DET)}
### 4.2 Topology-disjoint test - localization, abstention, latency
{table('test_topo', BASE, LOC + UNC)}
### 4.3 Chronological test (seen topologies) - detection
{table('test_chrono', BASE, DET)}
### 4.4 Chronological test - localization, abstention, latency
{table('test_chrono', BASE, LOC + UNC)}
![Baseline comparison](figures/fig1_baseline_comparison.png)
![Confusion](figures/fig3_confusion_matrix.png)
![Calibration and risk-coverage](figures/fig4_calibration_abstention.png)
![Latency](figures/fig6_latency.png)

### 4.5 Contextual comparison with Milestone 2 papers
{lit}
## 5. Ablation studies and robustness
Ablations remove one component at a time from the proposed model (ablation 4, raw-log vs grounded explanation, is in Sec. 6/Gap 3). Calibration does not change ranking, so its effect appears in ECE and abstention, not Top-1.
{abl_tbl}
![Ablation drops](figures/fig2_ablation_drops.png)

**Reading the table (topology-disjoint test).** Removing causal discovery {word(cB[0])} Top-1 by {abs(cB[0])*100:.2f} pp and detection F1 by {abs(cBf[0])*100:.2f} pp; removing topology constraints {word(nT[0])} Top-1 by {abs(nT[0])*100:.2f} pp; removing log features {word(nL[0])} Top-1 by {abs(nL[0])*100:.2f} pp, while keeping only template IDs (no semantic embedding) {word(nID[0])} it by {abs(nID[0])*100:.2f} pp - the unseen vendor-B wording is where the semantic embedding should matter; skipping calibration changed ECE by {nC[0]*100:+.2f} pp. Temporal-only differs from the proposed model by {tb[0]*100:+.2f} pp Top-1. Differences of one to two points are within seed-to-seed spread (see sd) and should not be over-interpreted with {ns} seeds.

### Robustness (seed 0, 300 mixed test windows, perturbation applied at inference only)
{rob_tbl}
![Robustness](figures/fig5_robustness.png)

## 6. Visual analytics workspace and case studies
The Streamlit workspace (`streamlit run app.py`) shows (a) a synchronized KPI/alarm timeline, (b) the observed topology with inferred causal edges as red arrows, (c) calibrated confidence, counter-evidence and abstention status, (d) the evidence-linked explanation with an audit trail (evidence JSON, SHA-256, verifier output) and an operator-feedback log. [TODO: insert 2-3 screenshots of the running dashboard here.] The figures below are static renderings of the same views.
{casetxt}
## 7. Discussion, limitations and conclusion
{gap}
**Strengths.** A single reproducible incident-level protocol; evidence-linked explanations that cannot contradict the ranker; abstention that trades a small coverage loss for higher selective accuracy; graceful degradation under noise, gaps and log loss (Sec. 5).
**Limitations.** (i) Everything is simulated by the same generator that defines the faults, so the causal and log components are partly tested against our own assumptions (e.g., co-drift distractors sit on non-adjacent nodes, which favours topology constraints). (ii) Small test sets (~{cfg['incidents']['test_topo']} and {cfg['incidents']['test_chrono']} incidents), {ns} seeds, no significance tests or confidence intervals. (iii) No real LLM was evaluated by default. (iv) The raw-log comparison uses a deterministic proxy. (v) Several Milestone 2 Step 7/11 items were not implemented (temporal-encoder ablation, causal-only baseline, unseen-fault tests, operator study). (vi) Literature comparisons are contextual only.
**Conclusion.** Within the simulator, combining temporal, topological and causal evidence with calibration and abstention improved false-alarm control and, modestly, localization over matched baselines; log semantics produced the largest localization effect; the grounded explanation layer removed contradictions with the model by construction. Whether these gains survive operational data, real LLMs and operator studies is the open work for the final phase.

## Reproduction
`pip install -r requirements.txt && python run_pipeline.py --seeds 3 && python make_figures.py && python make_report.py && streamlit run app.py`
"""
open(f"{o}/Phase3_Report.md", "w").write(report); print("report written", len(report.split()), "words")
