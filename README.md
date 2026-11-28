# telecom_rca - Explainable & causal visual analytics for telecom incident diagnosis (Phase 3)

```
telecom_rca/
  config.py       constants (KPIs, window, onset threshold)
  simulator.py    GNPy-inspired optical fault simulator: KPIs + vendor-specific logs + topology + ground truth (Steps 1-3)
  features.py     parsing, alignment, scaling (train-only fit), embeddings, causal pair evidence, stress perturbations (Steps 4-5)
  models.py       proposed Diagnoser + ablation variants, rule / RF baselines (Steps 6-7)
  explainer.py    evidence packet, grounded explainer (template/Ollama/Anthropic API), verifier, raw-log proxy
  evaluate.py     detection / localization / calibration / latency metrics, robustness (Steps 8-11)
run_pipeline.py   end-to-end experiment (seeds, splits manifest, artifacts)
make_figures.py   300-dpi figures + three case studies
make_report.py    populated Phase 3 report -> results/Phase3_Report.md
app.py            Streamlit workspace (timeline, topology + causal paths, confidence/abstention, explanation + audit trail)
```
Run: `pip install -r requirements.txt; python run_pipeline.py --seeds 3; python make_figures.py; python make_report.py; streamlit run app.py`
Real LLM: `python run_pipeline.py --llm ollama` (env OLLAMA_MODEL) or `--llm anthropic` (env ANTHROPIC_API_KEY, LLM_MODEL). Unverified LLM output falls back to the template.
Data are simulated; GNPy is not run. Results must be reported as the *simulated stratum*.
