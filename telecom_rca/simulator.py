"""Controlled optical-transport fault simulator (GNPy-inspired, self-contained).

Produces synchronized per-node KPI series, vendor-specific text logs, a physical topology
and ground-truth root cause / propagation tree. It is a *simulated stratum* (Milestone 2, Step 2).
"""
from dataclasses import dataclass, field
import numpy as np, networkx as nx
from .config import K, W, FAULTS

EFFECT = {  # root-node mean shift in noise-sigma units for [rx_power, osnr, log_ber, laser_bias]
    "fiber_attenuation": np.array([-9., -5., 6., 0.]),
    "edfa_noise":        np.array([-1., -9., 7., 0.]),
    "connector_loss":    np.array([-5., -1., 3., 0.]),
    "laser_drift":       np.array([0., -2., 2., 8.]),
    "gain_flap":         np.array([6., -2., 5., 0.]),
}
DOWN_MASK = np.array([.4, 1., 1., .1])   # downstream nodes see mainly signal-quality symptoms
EVT = {  # canonical event -> (vendor A wording, vendor B wording)
    "LOS": ("LOS detected on port <*>", "Loss of signal (LOS) alarm raised on port <*>"),
    "PWR_LOW": ("Optical power low on span <*>", "Rx optical power below threshold on span <*>"),
    "EDFA": ("EDFA <*> gain deviation <*> dB", "Amplifier <*> gain drift of <*> dB observed"),
    "LASER": ("Laser bias current high on transponder <*>", "Transponder <*> laser bias current exceeds limit"),
    "OSNR": ("OSNR below threshold on channel <*>", "Channel <*> optical SNR degraded below threshold"),
    "BER": ("Pre-FEC BER threshold crossed on channel <*>", "Channel <*> pre-FEC bit error rate threshold exceeded"),
    "LINK": ("Link degraded alarm on interface <*>", "Interface <*> reports degraded link quality"),
    "CONFIG": ("Config commit by user <*>", "Configuration change committed by operator <*>"),
    "FAN": ("Fan speed notice rack <*>", "Rack <*> fan speed adjusted"),
    "NTP": ("NTP sync completed offset <*> ms", "Time synchronization finished, offset <*> ms"),
}
ROOT_LOGS = {"fiber_attenuation": [("LOS", .6), ("PWR_LOW", .7)], "edfa_noise": [("EDFA", .7), ("OSNR", .4)],
             "connector_loss": [("PWR_LOW", .6), ("LOS", .2)], "laser_drift": [("LASER", .7)],
             "gain_flap": [("EDFA", .5), ("LOS", .3)]}
BENIGN = ["CONFIG", "FAN", "NTP"]


@dataclass
class Topology:
    tid: int; n: int; adj: np.ndarray; names: list; pos: dict; nominal: np.ndarray; vendor: str


@dataclass
class Window:
    wid: int; tid: int; t_start: float; kpi: np.ndarray; logs: list
    is_incident: bool; root: int; fault: str; affected: np.ndarray; parent: np.ndarray
    codrift: list; split: str = ""


def make_topology(tid, rng, n, chords, vendor):
    G = nx.cycle_graph(n); added = tries = 0
    while added < chords and tries < 300:
        u, v = map(int, rng.choice(n, 2, replace=False)); tries += 1
        if not G.has_edge(u, v): G.add_edge(u, v); added += 1
    pos = nx.spring_layout(G, seed=int(rng.integers(1_000_000)))
    return Topology(tid, n, nx.to_numpy_array(G).astype(bool), [f"N{i:02d}" for i in range(n)],
                    {i: np.array(p) for i, p in pos.items()}, rng.normal(0, 1.0, (n, K)), vendor)


def _render(tpl, rng):
    while "<*>" in tpl: tpl = tpl.replace("<*>", str(int(rng.integers(1, 60))), 1)
    return tpl


def _ar_noise(rng, shape, phi=.5):
    e = rng.standard_normal(shape); out = np.empty(shape); out[..., 0] = e[..., 0]
    for t in range(1, shape[-1]): out[..., t] = phi * out[..., t - 1] + np.sqrt(1 - phi ** 2) * e[..., t]
    return out


def simulate_window(topo, rng, is_incident, wid, t_start):
    N = topo.n; tt = np.arange(W); vi = 0 if topo.vendor == "A" else 1
    kpi = topo.nominal[:, :, None] + rng.normal(0, .3, (N, K, 1)) + 1.3 * _ar_noise(rng, (N, K, W))
    root, fault = -1, ""; affected = np.zeros(N, bool); parent = -np.ones(N, int); events = []; visited = set()
    if is_incident:
        root = int(rng.integers(N)); fault = FAULTS[int(rng.integers(len(FAULTS)))]
        s = rng.uniform(.4, 1.0); onset = {root: int(rng.integers(10, 15))}; amp = {root: s}
        visited = {root}; frontier = [root]
        for _ in range(2):
            nxt = []
            for p in frontier:
                for v in np.flatnonzero(topo.adj[p]):
                    if v in visited or rng.random() > .85: continue
                    visited.add(v); parent[v] = p; amp[v] = amp[p] * rng.uniform(.7, 1.7)
                    onset[v] = onset[p] + int(rng.integers(1, 3)); nxt.append(v)
            frontier = nxt
        for v in visited:
            e = EFFECT[fault] * amp[v] * (1. if v == root else DOWN_MASK)
            prof = np.tile(np.clip((tt - onset[v] + 1) / 3., 0, 1), (K, 1))
            if fault == "gain_flap": prof[0] *= np.sin(2 * np.pi * (tt - onset[v]) / 6.)
            kpi[v] += e[:, None] * prof; affected[v] = bool(np.abs(e).max() >= 2.0 or v == root)
        for ev, p in ROOT_LOGS[fault]:
            if rng.random() < .6 * p: events.append((root, min(W - 1, onset[root] + int(rng.integers(0, 3))), ev))
        for v in visited - {root}:
            for ev in ("OSNR", "BER", "LINK"):
                if affected[v] and rng.random() < .4: events.append((v, min(W - 1, onset[v] + int(rng.integers(0, 3))), ev))
    codrift = []   # benign shared-environment drift on mutually non-adjacent nodes (spurious correlation)
    if rng.random() < (.3 if is_incident else .4):
        for v in rng.permutation(N):
            if v in visited or any(topo.adj[v, c] for c in codrift): continue
            codrift.append(int(v))
            if len(codrift) >= int(rng.integers(2, 4)): break
        if len(codrift) >= 2:
            kd = int(rng.choice([0, 3])); d = rng.choice([-1, 1]) * rng.uniform(3.2, 5.); od = int(rng.integers(8, 22))
            for v in codrift:
                kpi[v, kd] += d * np.clip((tt - (od + int(rng.integers(-1, 2)) ) + 1) / 3., 0, 1)
                if rng.random() < .5: events.append((v, int(rng.integers(0, W)), "FAN"))
        else: codrift = []
    for v in range(N):
        for _ in range(rng.poisson(.15)): events.append((v, int(rng.integers(0, W)), str(rng.choice(BENIGN))))
    cand = [v for v in range(N) if not affected[v]]
    if cand and rng.random() < .30:
        events.append((int(rng.choice(cand)), int(rng.integers(0, W)), "LOS"))   # spurious alarm decoy
    logs = [(int(n), int(t), _render(EVT[e][vi], rng)) for n, t, e in sorted(events, key=lambda x: x[1])]
    return Window(wid, topo.tid, t_start, kpi, logs, is_incident, root, fault, affected, parent, codrift)


def build_dataset(seed, per_topo=200, n_seen=4, inc_frac=.6):
    rng = np.random.default_rng(seed); topos = []
    for i in range(n_seen): topos.append(make_topology(i, rng, int(rng.integers(10, 14)), int(rng.integers(3, 6)), "A"))
    topos += [make_topology(n_seen, rng, 16, 6, "A"), make_topology(n_seen + 1, rng, 18, 8, "B")]
    wins, wid, T = [], 0, 21 * 24 * 60
    for topo in topos:
        for t in np.sort(rng.uniform(0, T, per_topo)):
            wins.append(simulate_window(topo, rng, rng.random() < inc_frac, wid, float(t))); wid += 1
    ts = np.array([w.t_start for w in wins if w.tid < n_seen]); q60, q75 = np.quantile(ts, [.6, .75])
    for w in wins:
        w.split = "test_topo" if w.tid >= n_seen else "train" if w.t_start <= q60 else "val" if w.t_start <= q75 else "test_chrono"
    return topos, wins
