"""
Analysis and figures for the hardware tomography runs (hardware_runs/), used by Hardware_Results.ipynb.

    import hardware_analysis as HA
    runs = HA.load_runs()                    # every complete run in hardware_runs/, reconstructed once and cached
    df = HA.figures_of_merit(runs)           # one row per run, entry and decode mode
    HA.fig_fidelity(df).show()

Reconstruction (hardware_tomography.reconstruct) rebuilds every circuit to apply post-selection and decoding, which
takes minutes per run. Its result is cached in <run>/reconstruction.pkl, keyed by the SHA-256 of counts.json, the
code version of LogicalTomography/hardware_tomography and the source files the circuits come from; load_run(...,
refresh=True) rebuilds it. The raw counts are never modified.
"""
from __future__ import annotations

import os

os.environ.setdefault("QISKIT_PARALLEL", "FALSE")

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qiskit.circuit.library import IGate, TGate

import hardware_tomography as HT
from LogicalTomography import CARDINAL_STATES, DECODE_MODES, LOGICAL_PAULIS, pauli_transfer_matrix

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "hardware_runs"
CACHE_NAME = "reconstruction.pkl"

# Display order, names and colours of the protocols
PROTOCOL_STYLE = {
    "cs_nonft":                       ("CS, non-FT",                    "Code switching", "#1f77b4"),
    "cs_ft":                          ("CS, FT (original)",             "Code switching", "#4a90d9"),
    "cs_ft_revised":                  ("CS, FT (revised)",              "Code switching", "#9ecae1"),
    "msi_steane":                     ("MSI, Steane",                   "Injection",      "#d62728"),
    "msi_steane_distill_then_inject": ("MSI, Steane, distill→inject",  "Injection",      "#ff9896"),
    "msi_phys":                       ("MSI, physical qubit",           "Physical",       "#2ca02c"),
    "msi_phys_distilled":             ("MSI, physical, 15-to-1",        "Physical",       "#98df8a"),
}
BASELINE_STYLE = {
    "cs_nonft:identity":   ("Baseline: CS encode + readout",      "#7f7f7f"),
    "cs_ft:identity":      ("Baseline: CS-FT encode + readout",   "#a0a0a0"),
    "msi_steane:identity": ("Baseline: Steane encode + readout",  "#bcbcbc"),
    "msi_phys:identity":   ("Baseline: physical prep + readout",  "#d9d9d9"),
}
ENTRY_ORDER = list(PROTOCOL_STYLE) + list(BASELINE_STYLE)
CARDINAL_BLOCH = {"0": (0, 0, 1), "1": (0, 0, -1), "+": (1, 0, 0), "-": (-1, 0, 0), "r": (0, 1, 0), "l": (0, -1, 0)}
CARDINAL_NAME = {"0": "|0⟩", "1": "|1⟩", "+": "|+⟩", "-": "|−⟩", "r": "|+i⟩", "l": "|−i⟩"}
FULLY_DEPHASED_F_AVG = 2 / 3     # T followed by complete logical dephasing: F_process = 1/2
FULLY_DEPOLARIZED_F_AVG = 1 / 2  # complete logical depolarization: F_process = 1/4


def entry_name(entry):
    return PROTOCOL_STYLE[entry][0] if entry in PROTOCOL_STYLE else BASELINE_STYLE[entry][0]


def entry_color(entry):
    return PROTOCOL_STYLE[entry][2] if entry in PROTOCOL_STYLE else BASELINE_STYLE[entry][1]


def is_identity(entry):
    return entry.endswith(":identity")


def ideal_ptm(entry):
    return pauli_transfer_matrix(IGate() if is_identity(entry) else TGate())


#####################
##### Loading   #####
#####################

@dataclass
class Run:
    path: Path
    manifest: dict
    counts: dict
    results: dict                    # {entry: {decode mode: ProcessTomographyResult}}
    usage: dict = field(default_factory=dict)

    @property
    def dd(self):
        return bool(self.manifest.get("dynamical_decoupling"))

    @property
    def label(self):
        return f"{'DD' if self.dd else 'no DD'} ({self.path.name.split('_')[0]})"

    @property
    def qpu_seconds(self):
        return sum(v.get("quantum_seconds") or 0 for v in self.usage.values())


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cache_key(run_dir):
    sources = ("LogicalTomography.py", "hardware_tomography.py", "CodeSwitching.py", "CodeSwitchingFT.py",
               "MagicStateInjection.py", "MWDecoder.py", "Library.py", "LogicalGeneral.py")
    return {"counts": _sha256_file(run_dir / "counts.json"),
            **{f: _sha256_file(HERE / f) for f in sources if (HERE / f).exists()}}


def is_complete(run_dir):
    """A run with every job collected and full process tomography (6 inputs x 3 readouts)."""
    run_dir = Path(run_dir)
    if not (run_dir / "counts.json").exists():
        return False
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = json.loads((run_dir / "counts.json").read_text())
    return (len(manifest["labels"]) == 6 and len(manifest["bases"]) == 3
            and set(counts) == set(manifest["entries"]))


def load_run(run_dir, refresh=False, verbose=True):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = json.loads((run_dir / "counts.json").read_text())
    usage_path = run_dir / "qpu_usage.json"
    usage = json.loads(usage_path.read_text()) if usage_path.exists() else {}
    cache, key = run_dir / CACHE_NAME, _cache_key(run_dir)
    if cache.exists() and not refresh:
        stored = pickle.loads(cache.read_bytes())
        if stored.get("key") == key:
            return Run(run_dir, manifest, counts, stored["results"], usage)
        if verbose:
            print(f"{run_dir.name}: data or code changed since the cache was written, reconstructing")
    if verbose:
        print(f"{run_dir.name}: reconstructing (a few minutes, once) ...", flush=True)
    results = HT.reconstruct(run_dir)
    cache.write_bytes(pickle.dumps({"key": key, "results": results}))
    return Run(run_dir, manifest, counts, results, usage)


def load_runs(runs_dir=RUNS_DIR, refresh=False):
    """{run label: Run} for every complete run, oldest first."""
    runs = {}
    for run_dir in sorted(Path(runs_dir).iterdir()):
        if run_dir.is_dir() and is_complete(run_dir):
            run = load_run(run_dir, refresh=refresh)
            runs[run.label] = run
    return runs


def runs_table(runs):
    rows = []
    for label, run in runs.items():
        m = run.manifest
        rows.append({"run": label, "directory": run.path.name, "backend": m["backend"], "submitted": m["created"],
                     "calibration": m.get("calibration"), "dynamical decoupling": m.get("dynamical_decoupling") or "off",
                     "jobs": len(m["entries"]), "circuits": sum(len(e["order"]) for e in m["entries"].values()),
                     "shots / circuit": m["shots"], "QPU seconds": run.qpu_seconds})
    return pd.DataFrame(rows).set_index("run")


##############################
##### Figures of merit   #####
##############################

def xy_block_summary(ptm):
    """(XY contrast, rotation angle in degrees, Z preservation) of a PTM: how the logical equator is mapped."""
    R = np.asarray(ptm)[1:, 1:]
    xy = R[:2, :2]
    contrast = float(np.sqrt(abs(np.linalg.det(xy))))
    angle = float(np.degrees(np.arctan2(xy[1, 0] - xy[0, 1], xy[0, 0] + xy[1, 1])))
    return contrast, angle, float(R[2, 2])


def figures_of_merit(runs):
    """
    One row per run, entry and decode mode:
      F_process, F_avg (and standard errors), F_process_physical (closest CPTP map), acceptance, kept shots per
      circuit, linearity chi2;
      xy_contrast (1 ideal, 0 fully dephased), rotation_deg (45 for T, 0 for identity), z_preservation (1 ideal),
      nonunital (|t|: amplitude-damping-like drift);
      F_avg_spam_corrected: F_avg of ptm @ inv(ptm_baseline) (assumes the baseline's error happens around the gate
      in a way that commutes with it: a rough SPAM correction, no error bar);
      circuit cost from the manifest.
    """
    rows = []
    for label, run in runs.items():
        for entry, by_mode in run.results.items():
            info = run.manifest["entries"][entry]
            ideal = ideal_ptm(entry)
            gate = IGate() if is_identity(entry) else TGate()
            for mode, r in by_mode.items():
                row = {"run": label, "dd": run.dd, "entry": entry, "name": entry_name(entry),
                       "family": PROTOCOL_STYLE[entry][1] if entry in PROTOCOL_STYLE else "Baseline",
                       "identity": is_identity(entry), "decode": mode}
                if np.isnan(r.ptm).any():
                    rows.append(row)
                    continue
                F, F_err = r.process_fidelity(gate)
                A, A_err = r.average_gate_fidelity(gate)
                acceptance = float(np.mean(list(r.acceptance.values())))
                contrast, angle, z = xy_block_summary(r.ptm)
                row.update(F_process=F, F_process_err=F_err, F_avg=A, F_avg_err=A_err,
                           F_process_physical=r.process_fidelity_physical(gate), acceptance=acceptance,
                           kept_shots=acceptance * run.manifest["shots"], linearity_chi2=r.linearity_chi2[0],
                           xy_contrast=contrast, rotation_deg=angle, z_preservation=z,
                           nonunital=float(np.linalg.norm(r.ptm[1:, 0])),
                           two_qubit_gates=max(info["two_qubit_gates"]), depth=max(info["depth"]),
                           measurements=max(info["measurements"]), qubits=len(info["layout"]),
                           qpu_seconds=run.usage.get(entry, {}).get("quantum_seconds"))
                if not is_identity(entry):
                    base = run.results.get(f"{HT.BASELINE_OF[info['protocol']]}:identity", {}).get(mode)
                    if base is not None and not np.isnan(base.ptm).any():
                        try:
                            corrected = r.ptm @ np.linalg.inv(base.ptm)
                            row["F_avg_spam_corrected"] = (2 * float(np.sum(ideal * corrected)) / 4 + 1) / 3
                        except np.linalg.LinAlgError:
                            pass
                rows.append(row)
    df = pd.DataFrame(rows)
    df["order"] = df["entry"].map({e: i for i, e in enumerate(ENTRY_ORDER)})
    return df.sort_values(["order", "run", "decode"]).drop(columns="order").reset_index(drop=True)


def headline_table(df, decode="correct", metric="F_avg"):
    """Protocols x runs: metric ± error (as text) for one decode mode."""
    d = df[df.decode == decode].copy()
    d["value"] = d.apply(lambda r: f"{r[metric]:.3f} ± {r[metric + '_err']:.3f}" if pd.notna(r.get(metric)) else "–",
                         axis=1)
    d["acc"] = d["acceptance"].map(lambda a: f"{a:.0%}" if pd.notna(a) else "–")
    t = d.pivot_table(index="name", columns="run", values=["value", "acc"], aggfunc="first", sort=False)
    t.columns = [f"{metric} {run}" if k == "value" else f"kept {run}" for k, run in t.columns]
    order = [entry_name(e) for e in ENTRY_ORDER if entry_name(e) in t.index]
    return t.loc[order, sorted(t.columns, key=lambda c: (c.split(" ", 1)[1], c))]


##########################
##### Figures        #####
##########################

_RUN_PATTERNS = ["", "/", "x", "."]


def fig_fidelity(df, metric="F_avg", include_baselines=True):
    """Grouped bars per protocol and run, with a dropdown for the decode mode. Works in exported HTML too."""
    runs = list(dict.fromkeys(df.run))
    fig = go.Figure()
    visibility = {}
    for mode in DECODE_MODES:
        for k, run in enumerate(runs):
            d = df[(df.decode == mode) & (df.run == run) & (include_baselines | ~df.identity)]
            fig.add_bar(x=d.name, y=d[metric], name=run, legendgroup=run, showlegend=(mode == "correct"),
                        error_y=dict(type="data", array=d[metric + "_err"]) if metric + "_err" in d else None,
                        marker=dict(color=[entry_color(e) for e in d.entry], pattern_shape=_RUN_PATTERNS[k % 4],
                                    line=dict(color="black", width=0.5)),
                        customdata=np.stack([d.acceptance, d.kept_shots], axis=-1),
                        hovertemplate="%{x}<br>" + metric + " = %{y:.4f}<br>kept %{customdata[0]:.1%} "
                                      "(%{customdata[1]:.0f} shots/circuit)<extra>" + run + f", {mode}</extra>",
                        visible=(mode == "correct"))
            visibility.setdefault(mode, []).append(len(fig.data) - 1)
    buttons = [dict(label=f"decode: {mode}", method="update",
                    args=[{"visible": [i in visibility[mode] for i in range(len(fig.data))]}])
               for mode in DECODE_MODES]
    fig.update_layout(updatemenus=[dict(buttons=buttons, active=DECODE_MODES.index("correct"), x=1.0, y=1.15,
                                        xanchor="right")],
                      barmode="group", height=520, yaxis_title=metric, yaxis_range=[0, 1.02],
                      title=f"{metric} per protocol (pattern = run, colour = protocol)", legend_title="run")
    if metric == "F_avg":
        for y, text in [(FULLY_DEPHASED_F_AVG, "fully dephased T (2/3)"), (FULLY_DEPOLARIZED_F_AVG, "fully depolarized (1/2)")]:
            fig.add_hline(y=y, line_dash="dot", line_color="grey", annotation_text=text, annotation_position="top left")
    return fig


def fig_tradeoff(df, decode="correct", x="acceptance", y="F_avg", log_x=None):
    """Scatter of one figure of merit against another (default: fidelity vs fraction of shots kept)."""
    d = df[(df.decode == decode) & df[y].notna()]
    fig = go.Figure()
    symbols = ["circle", "diamond", "square", "triangle-up"]
    for k, run in enumerate(dict.fromkeys(d.run)):
        dr = d[d.run == run]
        fig.add_scatter(x=dr[x], y=dr[y], mode="markers", name=run,
                        error_y=dict(type="data", array=dr[y + "_err"]) if y + "_err" in dr else None,
                        marker=dict(size=13, symbol=symbols[k % 4], color=[entry_color(e) for e in dr.entry],
                                    line=dict(color="black", width=1)),
                        text=dr.name, hovertemplate="%{text}<br>" + x + " = %{x:.3g}<br>" + y + " = %{y:.4f}<extra>"
                                                     + run + "</extra>")
    log_x = (x == "acceptance") if log_x is None else log_x
    fig.update_layout(height=480, xaxis_title=x, yaxis_title=y, title=f"{y} vs {x} (decode: {decode})",
                      xaxis_type="log" if log_x else "linear", legend_title="run (symbol)")
    return fig


def fig_ptm(run, entry, decode="correct"):
    """Measured PTM, ideal PTM and their difference, with standard errors on hover."""
    r = run.results[entry][decode]
    ideal = ideal_ptm(entry)
    labels = ["I", "X", "Y", "Z"]
    fig = make_subplots(1, 3, subplot_titles=("measured", "ideal", "measured − ideal"), horizontal_spacing=0.08)
    for col, (M, cmin) in enumerate([(r.ptm, -1), (ideal, -1), (r.ptm - ideal, -1)], start=1):
        text = [[f"{M[i, j]:+.2f}" for j in range(4)] for i in range(4)]
        fig.add_heatmap(z=M, x=labels, y=labels, zmin=cmin, zmax=1, colorscale="RdBu", reversescale=True,
                        text=text, texttemplate="%{text}", showscale=(col == 3),
                        customdata=r.ptm_stderr, hovertemplate="out %{y}, in %{x}<br>%{z:+.3f} ± %{customdata:.3f}"
                                                             "<extra></extra>", row=1, col=col)
        fig.update_yaxes(autorange="reversed", row=1, col=col)
    contrast, angle, z = xy_block_summary(r.ptm)
    fig.update_layout(height=380, title=f"{entry_name(entry)}, {run.label}, decode {decode}: Pauli transfer matrix "
                                        f"(XY contrast {contrast:.2f}, rotation {angle:.0f}°, Z kept {z:.2f})")
    return fig


def _sphere():
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    return go.Surface(x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), z=np.cos(v), opacity=0.08, showscale=False,
                      colorscale=[[0, "grey"], [1, "grey"]], hoverinfo="skip")


def fig_bloch(run, entry, decode="correct"):
    """Output Bloch vectors for the six cardinal inputs: measured (filled) vs ideal (open), joined by a line."""
    r = run.results[entry][decode]
    R_ideal = ideal_ptm(entry)[1:, 1:]
    fig = go.Figure([_sphere()])
    colors = ["#1f77b4", "#aec7e8", "#d62728", "#ff9896", "#2ca02c", "#98df8a"]
    for label, color in zip(CARDINAL_STATES, colors):
        ideal = R_ideal @ np.array(CARDINAL_BLOCH[label])
        state = r.states[label]
        b, e = state.bloch, state.bloch_stderr
        name = f"in {CARDINAL_NAME[label]}"
        fig.add_scatter3d(x=[ideal[0], b[0]], y=[ideal[1], b[1]], z=[ideal[2], b[2]], mode="lines",
                          line=dict(color=color, width=4, dash="dot"), legendgroup=name, showlegend=False,
                          hoverinfo="skip")
        fig.add_scatter3d(x=[ideal[0]], y=[ideal[1]], z=[ideal[2]], mode="markers", legendgroup=name, showlegend=False,
                          marker=dict(size=6, color="white", line=dict(color=color, width=4)),
                          hovertemplate=f"{name}: ideal output ({ideal[0]:+.2f}, {ideal[1]:+.2f}, {ideal[2]:+.2f})"
                                        "<extra></extra>")
        fig.add_scatter3d(x=[b[0]], y=[b[1]], z=[b[2]], mode="markers", name=name, legendgroup=name,
                          marker=dict(size=7, color=color),
                          hovertemplate=f"{name}: measured ({b[0]:+.3f}±{e[0]:.3f}, {b[1]:+.3f}±{e[1]:.3f}, "
                                        f"{b[2]:+.3f}±{e[2]:.3f})<br>kept {np.mean(state.acceptance):.1%}<extra></extra>")
    for axis, (x, y, z) in {"X": (1.25, 0, 0), "Y": (0, 1.25, 0), "Z": (0, 0, 1.25)}.items():
        fig.add_scatter3d(x=[0, x], y=[0, y], z=[0, z], mode="lines+text", text=["", axis], showlegend=False,
                          line=dict(color="black", width=2), hoverinfo="skip")
    fig.update_layout(height=560, title=f"{entry_name(entry)}, {run.label}, decode {decode}: output states "
                                        "(open = ideal, filled = measured)",
                      scene=dict(aspectmode="cube", xaxis=dict(range=[-1.3, 1.3]), yaxis=dict(range=[-1.3, 1.3]),
                                 zaxis=dict(range=[-1.3, 1.3])))
    return fig


def fig_equator(runs, entries=None, decode="correct"):
    """
    Image of the logical equator (all states with <Z> = 0) under each measured process, one panel per protocol:
    a perfect T maps the unit circle onto itself rotated by 45°; dephasing shrinks it towards the centre, a
    coherent phase error rotates it further, a non-unital error shifts it.
    """
    entries = entries or [e for e in PROTOCOL_STYLE if any(e in run.results for run in runs.values())]
    cols = 4
    rows = -(-len(entries) // cols)
    fig = make_subplots(rows, cols, subplot_titles=[entry_name(e) for e in entries], horizontal_spacing=0.04,
                        vertical_spacing=0.12)
    theta = np.linspace(0, 2 * np.pi, 121)
    circle = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    dashes = ["solid", "dash", "dot", "dashdot"]
    for i, entry in enumerate(entries):
        row, col = i // cols + 1, i % cols + 1
        fig.add_scatter(x=circle[0], y=circle[1], mode="lines", line=dict(color="lightgrey"), showlegend=False,
                        hoverinfo="skip", row=row, col=col)
        ideal = ideal_ptm(entry)[1:, 1:] @ circle
        fig.add_scatter(x=[0, ideal[0, 0]], y=[0, ideal[1, 0]], mode="lines+markers", line=dict(color="black"),
                        name="ideal image of |+⟩", showlegend=(i == 0), legendgroup="ideal",
                        hovertemplate="ideal: |+⟩ → (%{x:.2f}, %{y:.2f})<extra></extra>", row=row, col=col)
        for k, (label, run) in enumerate(runs.items()):
            if entry not in run.results:
                continue
            ptm = run.results[entry][decode].ptm
            if np.isnan(ptm).any():
                continue
            image = ptm[1:, 1:] @ circle + ptm[1:, :1]
            contrast, angle, _ = xy_block_summary(ptm)
            fig.add_scatter(x=image[0], y=image[1], mode="lines", line=dict(color=entry_color(entry), dash=dashes[k % 4],
                                                                              width=2.5),
                            name=label, legendgroup=label, showlegend=(i == 0),
                            hovertemplate=f"{label}: contrast {contrast:.2f}, rotation {angle:.0f}°<extra></extra>",
                            row=row, col=col)
            fig.add_scatter(x=[image[0, 0]], y=[image[1, 0]], mode="markers", marker=dict(color=entry_color(entry), size=8),
                            showlegend=False, hovertemplate=f"{label}: |+⟩ → (%{{x:.2f}}, %{{y:.2f}})<extra></extra>",
                            row=row, col=col)
        fig.update_xaxes(range=[-1.15, 1.15], showticklabels=False, row=row, col=col)
        fig.update_yaxes(range=[-1.15, 1.15], showticklabels=False, scaleanchor=f"x{i + 1 if i else ''}",
                         row=row, col=col)
    fig.update_layout(height=330 * rows, title=f"Logical equator under each gate (decode {decode}): grey = unit "
                                               "circle, line style = run, black = ideal image of |+⟩")
    return fig


def fig_error_anatomy(df, decode="correct"):
    """Per protocol and run: Z preservation, XY contrast and the rotation-angle error of the equator."""
    d = df[(df.decode == decode) & ~df.identity & df.F_avg.notna()].copy()
    d["rotation_error_deg"] = d.rotation_deg - 45
    fig = make_subplots(1, 3, subplot_titles=("Z preserved (ideal 1)", "XY contrast (ideal 1, dephased 0)",
                                              "rotation − 45° (coherent phase error)"), horizontal_spacing=0.07)
    for k, run in enumerate(dict.fromkeys(d.run)):
        dr = d[d.run == run]
        for col, metric in enumerate(["z_preservation", "xy_contrast", "rotation_error_deg"], start=1):
            fig.add_bar(x=dr.name, y=dr[metric], name=run, legendgroup=run, showlegend=(col == 1),
                        marker=dict(color=[entry_color(e) for e in dr.entry], pattern_shape=_RUN_PATTERNS[k % 4],
                                    line=dict(color="black", width=0.5)),
                        hovertemplate="%{x}<br>%{y:.3f}<extra>" + run + "</extra>", row=1, col=col)
    fig.update_layout(barmode="group", height=480, title=f"Anatomy of the logical error (decode {decode})",
                      legend_title="run (pattern)")
    fig.update_yaxes(range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(range=[0, 1.05], row=1, col=2)
    return fig


def fig_dd_effect(df, decode="correct", metric="F_avg"):
    """Change of a figure of merit with dynamical decoupling (DD run minus no-DD run), with combined errors."""
    d = df[df.decode == decode]
    on, off = d[d.dd], d[~d.dd]
    if on.empty or off.empty:
        raise ValueError("needs one run with and one without dynamical decoupling")
    on = on.drop_duplicates("entry", keep="last").set_index("entry")
    off = off.drop_duplicates("entry", keep="last").set_index("entry")
    entries = [e for e in ENTRY_ORDER if e in on.index and e in off.index]
    delta = on.loc[entries, metric] - off.loc[entries, metric]
    err = np.sqrt(on.loc[entries, metric + "_err"] ** 2 + off.loc[entries, metric + "_err"] ** 2)
    fig = go.Figure(go.Bar(x=[entry_name(e) for e in entries], y=delta, error_y=dict(type="data", array=err),
                           marker=dict(color=[entry_color(e) for e in entries], line=dict(color="black", width=0.5)),
                           hovertemplate="%{x}<br>Δ = %{y:+.4f}<extra></extra>"))
    fig.add_hline(y=0, line_color="black")
    fig.update_layout(height=430, yaxis_title=f"Δ {metric} (DD − no DD)",
                      title=f"Effect of dynamical decoupling on {metric} (decode {decode}; bars ± 1 standard error)")
    return fig


def fault_analysis_table(here=HERE):
    """Single-fault analysis results (cs_ft_fault_analysis_<variant>.json) as a table."""
    rows = []
    for path in sorted(Path(here).glob("cs_ft_fault_analysis_*.json")):
        r = json.loads(path.read_text())
        for label, info in r["per_input"].items():
            rows.append({"variant": r["variant"], "description": r["description"], "input": CARDINAL_NAME.get(label, label),
                         "single faults": info.get("n_faults"), "failing": info.get("n_failing_faults"),
                         "always rejected": info.get("n_always_rejected"),
                         "fault-free kept": info.get("fault_free_keep"),
                         "shots per fault": r["shots"]})
    return pd.DataFrame(rows)


def fig_fault_analysis(table):
    order = {"original-ibm": 0, "fix1-ibm": 1, "revised-ibm": 2}
    t = table.assign(o=table.variant.map(order).fillna(9)).sort_values(["o", "input"])
    fig = go.Figure()
    for label in dict.fromkeys(t.input):
        d = t[t.input == label]
        fig.add_bar(x=d.variant, y=d.failing, name=f"input {label}", text=d.failing, textposition="outside",
                    customdata=d["single faults"], hovertemplate="%{x}<br>%{y} of %{customdata} single faults leave a "
                                                                 "kept logical error<extra>" + label + "</extra>")
    fig.update_layout(barmode="group", height=420, yaxis_title="single faults with a kept logical error",
                      title="Single-fault analysis of the hardware FT switch (0 = fault tolerant)")
    return fig


##############################
##### Raw-data explorer  #####
##############################

_CIRCUIT_CACHE = {}


def _circuits(run, entry):
    key = (str(run.path), entry)
    if key not in _CIRCUIT_CACHE:
        info = run.manifest["entries"][entry]
        _CIRCUIT_CACHE[key] = HT.logical_circuits(HT.PROTOCOLS[info["protocol"]], info["identity"],
                                                  run.manifest["labels"], run.manifest["bases"])
    return _CIRCUIT_CACHE[key]


def shot_breakdown(run, entry, label, basis):
    """For one circuit: shots rejected by post-selection, and per decode mode the logical outcomes and discards."""
    info = run.manifest["entries"][entry]
    protocol = HT.PROTOCOLS[info["protocol"]]
    circuits = _circuits(run, entry)
    index = list(circuits).index((label, basis))
    raw = run.counts[entry][index]
    circuit = circuits[(label, basis)]
    marginal = protocol.tomography.marginal(raw, circuit)
    total, kept = sum(raw.values()), sum(marginal.values())
    tomo = protocol.tomography
    rows = []
    for mode in DECODE_MODES:
        outcomes = {0: 0, 1: 0, None: 0}
        for bits, n in marginal.items():
            o = tomo._logical_outcome(tomo.plans[basis], bits, "raw" if tomo.method == "ancilla" else mode)
            outcomes[o if o in (0, 1) else None] += n
        rows.append({"decode": mode, "shots": total, "rejected by post-selection": total - kept,
                     "discarded by decoder": outcomes[None], "+1": outcomes[0], "−1": outcomes[1],
                     f"⟨{basis}_L⟩": (outcomes[0] - outcomes[1]) / max(1, outcomes[0] + outcomes[1])})
    return pd.DataFrame(rows).set_index("decode"), raw


def explorer(runs):
    """ipywidgets explorer: run, protocol, decode mode -> PTM, Bloch sphere, per-input table, raw shot breakdown."""
    import ipywidgets as W
    from IPython.display import display

    run_w = W.Dropdown(options=list(runs), description="run")
    entry_w = W.Dropdown(options=[(entry_name(e), e) for e in ENTRY_ORDER if e in next(iter(runs.values())).results],
                         description="protocol", layout=W.Layout(width="420px"))
    mode_w = W.ToggleButtons(options=list(DECODE_MODES), value="correct", description="decode")
    label_w = W.Dropdown(options=[(CARDINAL_NAME[c], c) for c in CARDINAL_STATES], value="+", description="input")
    basis_w = W.ToggleButtons(options=list(LOGICAL_PAULIS), value="X", description="readout")
    out = W.Output()

    def show(*_):
        run, entry, mode = runs[run_w.value], entry_w.value, mode_w.value
        out.clear_output(wait=True)
        with out:
            r = run.results[entry][mode]
            fig_ptm(run, entry, mode).show()
            fig_bloch(run, entry, mode).show()
            states = pd.DataFrame({CARDINAL_NAME[c]: {**{f"⟨{p}⟩": f"{r.states[c].bloch[i]:+.3f} ± "
                                                             f"{r.states[c].bloch_stderr[i]:.3f}"
                                                         for i, p in enumerate(LOGICAL_PAULIS)},
                                                      "ideal": "(" + ", ".join(f"{v:+.2f}" for v in
                                                                               ideal_ptm(entry)[1:, 1:] @ np.array(
                                                                                   CARDINAL_BLOCH[c])) + ")",
                                                      "kept": f"{np.mean(r.states[c].acceptance):.1%}"}
                                   for c in CARDINAL_STATES}).T
            display(W.HTML("<b>Output state per input</b>"), states)
            breakdown, raw = shot_breakdown(run, entry, label_w.value, basis_w.value)
            display(W.HTML(f"<b>Shots of the circuit: input {CARDINAL_NAME[label_w.value]}, "
                           f"{basis_w.value}_L readout</b>"), breakdown)
            top = pd.Series(raw).sort_values(ascending=False).head(10)
            display(W.HTML("<b>Ten most frequent raw outcomes</b> (registers, last-added first: "
                           + ", ".join(c.name for c in reversed(_circuits(run, entry)[(label_w.value, basis_w.value)].cregs))
                           + ")"), top.to_frame("count"))

    for w in (run_w, entry_w, mode_w, label_w, basis_w):
        w.observe(show, names="value")
    show()
    return W.VBox([W.HBox([run_w, entry_w]), mode_w, W.HBox([label_w, basis_w]), out])
