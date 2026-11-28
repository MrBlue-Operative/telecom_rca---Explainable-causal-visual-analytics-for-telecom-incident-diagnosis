"""Grounded explanation layer. The LLM (or deterministic template) receives ONLY the structured evidence packet.
It never touches scores; a verifier rejects any output that names unsupported nodes or a different root."""
import json, os, re, hashlib, urllib.request
import numpy as np
from .config import KPIS, W
from .features import mask

NODE = re.compile(r"\bN\d{2}\b")


def build_evidence(topo, w, pred, fx, k=3):
    """Structured evidence packet: top-k candidates, KPI deviations, logs, causal path, counter-evidence."""
    wf = fx.featurize(w); order = np.argsort(-pred["probs"])[:k]; name = topo.names; Wc = pred["Wc"]; cands = []
    for n in order:
        n = int(n); cands.append(dict(node=name[n], prob=round(float(pred["probs"][n]), 3), anomaly=round(float(pred["anomaly"][n]), 3),
            kpi_shift_sigma={KPIS[i]: round(float(wf.z[n, i, -10:].mean()), 1) for i in range(len(KPIS))},
            onset_minute=int(wf.onset[n]) if wf.onset[n] < W else None,
            logs=sorted({mask(t) for m, _, t in w.logs if m == n})[:4]))
    top = int(pred["top"]); path = []; cur, seen = top, {top}
    while True:   # greedy strongest downstream causal chain from the top candidate
        sc = Wc[cur] * pred["anomaly"]; sc[list(seen)] = 0
        if sc.max() < .15: break
        nxt = int(sc.argmax()); path.append(dict(src=name[cur], dst=name[nxt], weight=round(float(Wc[cur, nxt]), 2))); seen.add(nxt); cur = nxt
    counter = []
    for p in np.flatnonzero(Wc[:, top] * pred["anomaly"] > .3):
        counter.append(f"{name[p]} may be an upstream cause of {name[top]} (edge weight {Wc[p, top]:.2f})")
    big = [name[n] for n in np.flatnonzero(pred["anomaly"] > .5) if n != top and abs(wf.z[n, :, -10:].mean(-1)).max() > abs(wf.z[top, :, -10:].mean(-1)).max()]
    if big: counter.append(f"larger KPI deviation observed at {', '.join(big[:3])} than at {name[top]}")
    if not cands[0]["logs"]: counter.append(f"no alarm/log evidence at {name[top]}")
    if pred["margin"] < .15: counter.append(f"runner-up {cands[1]['node']} is close (margin {pred['margin']:.2f})")
    return dict(window_id=w.wid, detected=bool(pred["detected"]), detection_prob=round(pred["det_prob"], 3), top_candidates=cands,
                predicted_fault_type=pred["fault"], causal_path=path, counter_evidence=counter, confidence=round(pred["conf"], 3),
                abstain=bool(pred["abstain"]), allowed_nodes=sorted({c["node"] for c in cands} | {p["src"] for p in path} | {p["dst"] for p in path}))


def template_explanation(ev):
    c = ev["top_candidates"][0]; kp = ", ".join(f"{k} {v:+.1f}sigma" for k, v in c["kpi_shift_sigma"].items() if abs(v) >= 2) or "no large KPI shift"
    txt = f"Most likely root cause: {c['node']} (confidence {ev['confidence']:.2f}"
    txt += ", ESCALATE to an engineer: evidence is weak or contradictory). " if ev["abstain"] else "). "
    txt += f"Observed at {c['node']}: {kp}"
    txt += f"; first deviation at minute {c['onset_minute']}. " if c["onset_minute"] is not None else ". "
    if c["logs"]: txt += f"Alarms there: {'; '.join(c['logs'][:2]).replace('<*>', '#')}. "
    if ev["causal_path"]: txt += "Inferred propagation: " + ", ".join(f"{p['src']}->{p['dst']} (w={p['weight']})" for p in ev["causal_path"]) + ". "
    if ev["predicted_fault_type"]: txt += f"Fault signature resembles {ev['predicted_fault_type'].replace('_', ' ')}. "
    if ev["counter_evidence"]: txt += "Counter-evidence: " + "; ".join(ev["counter_evidence"]) + "."
    return txt


PROMPT = ("You are a network operations assistant. Using ONLY the JSON evidence below, write a short plain-English diagnosis. "
          "Start with 'Most likely root cause: <node>'. Do not mention any node, number or alarm that is not in the JSON. "
          "Do not change confidence values. Mention counter-evidence and recommend escalation if abstain is true.\nEVIDENCE:\n")


def call_llm(prompt, backend):
    """backend: 'template' | 'ollama' (OLLAMA_MODEL, default llama3.2) | 'anthropic' (ANTHROPIC_API_KEY, LLM_MODEL)."""
    if backend == "ollama":
        req = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate"),
            json.dumps({"model": os.environ.get("OLLAMA_MODEL", "llama3.2"), "prompt": prompt, "stream": False, "options": {"temperature": 0}}).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=120).read())["response"].strip()
    if backend == "anthropic":
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps({"model": os.environ["LLM_MODEL"], "max_tokens": 400, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}).encode(), {"Content-Type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
        return json.loads(urllib.request.urlopen(req, timeout=120).read())["content"][0]["text"].strip()
    raise ValueError(backend)


def verify(text, ev):
    m = re.search(r"Most likely root cause:\s*(N\d{2})", text)
    ok_root = bool(m) and m.group(1) == ev["top_candidates"][0]["node"]
    bad = sorted(set(NODE.findall(text)) - set(ev["allowed_nodes"]))
    return ok_root and not bad, dict(root_matches_model=ok_root, unsupported_nodes=bad)


def grounded_explain(ev, backend="template"):
    """Returns (text, audit). Falls back to the deterministic template if the LLM output fails verification."""
    prompt = PROMPT + json.dumps(ev, indent=1); used, rejected, text = backend, False, None
    if backend != "template":
        try:
            text = call_llm(prompt, backend); good, info = verify(text, ev)
            if not good: rejected, text = True, None
        except Exception as e: info = {"error": str(e)}; rejected = True
    else: info = {}
    if text is None: text, used = template_explanation(ev), "template" + ("(fallback)" if backend != "template" else "")
    audit = dict(backend=used, llm_rejected=rejected, verifier=info, evidence_sha256=hashlib.sha256(json.dumps(ev, sort_keys=True).encode()).hexdigest()[:16], prompt_chars=len(prompt))
    return text, audit


# ---- ungrounded comparison: explanation written from raw log lines only ---------------------------------
def raw_prompt(w, topo):
    lines = "\n".join(f"t={t:02d} {topo.names[n]} {txt}" for n, t, txt in w.logs)
    return "You are a network operations assistant. Given these raw logs, state the root cause node and propagation.\nLOGS:\n" + lines


ROOT_WORDS = ("los", "loss of signal", "power low", "below threshold on span", "gain", "amplifier", "laser", "bias")
def raw_log_proxy(w, topo, backend="proxy"):
    """Deterministic proxy for a raw-log reader (NOT a real LLM): blames the node with the earliest/most root-type alarms.
    With backend='ollama'/'anthropic' a real model answers raw_prompt()."""
    if backend != "proxy": return call_llm(raw_prompt(w, topo), backend)
    sc = {}
    for n, t, txt in w.logs:
        if any(k in txt.lower() for k in ROOT_WORDS): sc[n] = sc.get(n, 0) + 1 + (W - t) / W
    if not sc: return "Most likely root cause: unknown (no root-type alarms in the logs)."
    r = max(sc, key=sc.get); nb = sorted({m for m, _, _ in w.logs if m != r and topo.adj[r, m]})
    return f"Most likely root cause: {topo.names[r]}. Propagation: " + ", ".join(f"{topo.names[r]}->{topo.names[m]}" for m in nb) + "."


def explanation_claims_vs_truth(text, w, topo):
    """Check an explanation against simulator ground truth. Returns (root_correct, n_edge_claims, n_edge_correct, n_unaffected_nodes_mentioned)."""
    m = re.search(r"Most likely root cause:\s*(N\d{2})", text); root_ok = bool(m) and topo.names.index(m.group(1)) == w.root if m else False
    edges = re.findall(r"(N\d{2})\s*(?:->|\u2192)\s*(N\d{2})", text); good = 0
    for a, b in edges:
        i, j = topo.names.index(a), topo.names.index(b); good += int(w.parent[j] == i)
    ment = {topo.names.index(x) for x in NODE.findall(text) if x in topo.names}
    return root_ok, len(edges), good, sum(1 for n in ment if not w.affected[n])
