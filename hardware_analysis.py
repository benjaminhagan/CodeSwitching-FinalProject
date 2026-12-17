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
from qiskit.quantum_info import Statevector

import hardware_tomography as HT
from LogicalTomography import CARDINAL_STATES, DECODE_MODES, LOGICAL_PAULIS, bloch_vector, pauli_transfer_matrix

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "hardware_runs"
CACHE_NAME = "reconstruction.pkl"

# Short label (used in tables and legends) and description of each known run, keyed by directory name. Runs not
# listed here are labelled "DD (<timestamp>)" / "no DD (<timestamp>)".
RUN_INFO = {
    "20261217-034922_ibm_chicago_full_noDD": (
        "full, no DD",
        "Every protocol and baseline, no dynamical decoupling. CS non-FT inputs prepared with logical H/S gates "
        "after encoding."),
    "20261217-035222_ibm_chicago_full_DD": (
        "full, DD",
        "The same circuits and device qubits as 'full, no DD', with X-X dynamical decoupling added after "
        "transpilation."),
    "20261217-134505_ibm_chicago_cs_ibm_switch": (
        "CS rerun, no DD",
        "Code switching with the current code (2026-12-17 12:52 pull: CodeSwitchingFT's switch_steane_to_tot_ibm "
        "prepares qubits 7-9 itself): CS non-FT with cardinal-state initialization, and the standard "
        "LogicalCircuitFT (stays in [[10,1,2]]) with its switch-only baseline."),
}

# Display order, names and colours of the protocols
PROTOCOL_STYLE = {
    "cs_nonft":                       ("CS, non-FT",                    "Code switching", "#1f77b4"),
    "cs_ft":                          ("CS, FT (original)",             "Code switching", "#4a90d9"),
    "cs_ft_revised":                  ("CS, FT (revised)",              "Code switching", "#9ecae1"),
    "cs_ft_standard":                 ("CS, FT",                        "Code switching", "#08519c"),
    "msi_steane":                     ("MSI, Steane",                   "Injection",      "#d62728"),
    "msi_steane_distill_then_inject": ("MSI, Steane, distill→inject",  "Injection",      "#ff9896"),
    "msi_phys":                       ("MSI, physical qubit",           "Physical",       "#2ca02c"),
    "msi_phys_distilled":             ("MSI, physical, 15-to-1",        "Physical",       "#98df8a"),
}
BASELINE_STYLE = {
    "cs_nonft:identity":   ("Baseline: CS encode + readout",      "#7f7f7f"),
    "cs_ft:identity":      ("Baseline: CS-FT encode + readout",   "#a0a0a0"),
    "cs_ft_standard:identity": ("Baseline: CS-FT switch only (no T)", "#8c8c8c"),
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
    name: str = ""                   # display label; overrides RUN_INFO (used for the merged comparison dataset)

    @property
    def dd(self):
        return bool(self.manifest.get("dynamical_decoupling"))

    @property
    def label(self):
        if self.name:
            return self.name
        if self.path.name in RUN_INFO:
            return RUN_INFO[self.path.name][0]
        return f"{'DD' if self.dd else 'no DD'} ({self.path.name.split('_')[0]})"

    @property
    def description(self):
        return RUN_INFO.get(self.path.name, ("", ""))[1]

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


# The CS vs MSI comparison: each entry is taken from the most recent run that measured it with the current code.
# Both runs: ibm_chicago, no dynamical decoupling, 4000 shots, optimization level 2, seed 11.
MSI_RUN = "20261217-034922_ibm_chicago_full_noDD"
CS_RUN = "20261217-134505_ibm_chicago_cs_ibm_switch"
COMPARISON = {
    "cs_nonft": CS_RUN, "cs_ft_standard": CS_RUN,
    "msi_steane": MSI_RUN, "msi_steane_distill_then_inject": MSI_RUN, "msi_phys": MSI_RUN, "msi_phys_distilled": MSI_RUN,
    "cs_nonft:identity": CS_RUN, "cs_ft_standard:identity": CS_RUN,
    "msi_steane:identity": MSI_RUN, "msi_phys:identity": MSI_RUN,
}
COMPARISON_LABEL = "ibm_chicago, no DD"


def load_comparison(selection=COMPARISON, label=COMPARISON_LABEL, runs_dir=RUNS_DIR, refresh=False):
    """
    One Run holding the entries of `selection` ({entry: run directory}), each taken from its own hardware run.
    The manifest keeps every entry's own metadata, plus "source" (directory), "submitted" and "calibration".
    """
    loaded = {d: load_run(Path(runs_dir) / d, refresh=refresh) for d in dict.fromkeys(selection.values())}
    first = next(iter(loaded.values())).manifest
    for d, run in loaded.items():
        for key in ("backend", "shots", "labels", "bases", "optimization_level", "seed_transpiler"):
            if run.manifest[key] != first[key]:
                raise ValueError(f"{d}: {key} differs from the other runs; the comparison would not be matched")
        if run.dd:
            raise ValueError(f"{d} used dynamical decoupling; the comparison is for runs without it")
    manifest = {k: first[k] for k in ("backend", "shots", "labels", "bases", "optimization_level", "seed_transpiler")}
    manifest.update(dynamical_decoupling=None, entries={})
    results, counts, usage = {}, {}, {}
    for entry, d in selection.items():
        run = loaded[d]
        manifest["entries"][entry] = {**run.manifest["entries"][entry], "source": d,
                                      "submitted": run.manifest["created"],
                                      "calibration": run.manifest.get("calibration")}
        results[entry], counts[entry] = run.results[entry], run.counts[entry]
        if entry in run.usage:
            usage[entry] = run.usage[entry]
    return Run(Path(runs_dir) / "comparison", manifest, counts, results, usage, name=label)


def sources_table(run):
    """Per entry of a (comparison) run: the hardware run it comes from, its calibration and its cost."""
    rows = []
    for entry in [e for e in ENTRY_ORDER if e in run.manifest["entries"]]:
        info = run.manifest["entries"][entry]
        rows.append({"protocol / baseline": entry_name(entry), "hardware run": info.get("source", run.path.name),
                     "submitted": info.get("submitted"), "calibration": info.get("calibration"),
                     "device qubits": len(info["layout"]), "2q gates": max(info["two_qubit_gates"]),
                     "depth": max(info["depth"]), "measurements": max(info["measurements"]),
                     "QPU s": run.usage.get(entry, {}).get("quantum_seconds"), "job id": info["job_id"]})
    return pd.DataFrame(rows).set_index("protocol / baseline")


def comparison_table(df, decode="correct"):
    """
    One row per protocol (T gates first, then baselines): F_avg in the chosen decode mode and in the best mode,
    shots kept, error anatomy and device cost.
    """
    d = df[df.decode == decode].set_index("entry")
    preference = {"correct": 0, "raw": 1, "detect": 2}   # among equal fidelities (no checks), report "correct"
    best = (df[df.F_avg.notna()].assign(_p=df.decode.map(preference), _f=df.F_avg.round(6))
            .sort_values(["_f", "_p"], ascending=[False, True]).drop_duplicates("entry").set_index("entry"))
    rows = []
    for entry in [e for e in ENTRY_ORDER if e in d.index]:
        r, b = d.loc[entry], best.loc[entry]
        rows.append({"protocol": entry_name(entry), "family": r.family,
                     f"F_avg ({decode})": f"{r.F_avg:.3f} ± {r.F_avg_err:.3f}", f"kept ({decode})": f"{r.acceptance:.0%}",
                     "best F_avg": f"{b.F_avg:.3f} ± {b.F_avg_err:.3f}", "best decode": b.decode,
                     "kept (best)": f"{b.acceptance:.0%}",
                     "XY contrast": round(r.xy_contrast, 3), "Z preserved": round(r.z_preservation, 3),
                     "rotation (°)": round(r.rotation_deg, 0),
                     "F_avg, phase error removed": round(r.F_avg_phase_corrected, 3),
                     "2q gates": int(r.two_qubit_gates), "depth": int(r.depth), "qubits": int(r.qubits)})
    return pd.DataFrame(rows).set_index("protocol")


def runs_table(runs):
    rows = []
    for label, run in runs.items():
        m = run.manifest
        rows.append({"run": label, "what it is": run.description, "protocols": ", ".join(
                         e for e in m["entries"] if not is_identity(e)),
                     "directory": run.path.name, "backend": m["backend"], "submitted": m["created"],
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


_RZ_GRID = np.radians(np.arange(-180, 180, 0.25))
_RZ_PTMS = None


def phase_corrected(ptm, entry):
    """
    (F_avg, correction in degrees) after the best logical Z rotation is appended to the measured process: the
    fidelity the protocol would reach if its coherent phase error were removed. A diagnostic of how much of the error
    is a systematic phase (in principle calibratable) rather than dephasing; not an achievable fidelity, since an
    arbitrary logical Z rotation is itself non-Clifford.
    """
    global _RZ_PTMS
    if _RZ_PTMS is None:
        from qiskit.circuit.library import RZGate
        _RZ_PTMS = np.array([pauli_transfer_matrix(RZGate(t)) for t in _RZ_GRID])
    F_process = np.einsum("ij,kil,lj->k", ideal_ptm(entry), _RZ_PTMS, np.asarray(ptm)) / 4
    k = int(np.argmax(F_process))
    return (2 * float(F_process[k]) + 1) / 3, float(np.degrees(_RZ_GRID[k]))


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
                           F_avg_phase_corrected=phase_corrected(r.ptm, entry)[0],
                           phase_error_deg=-phase_corrected(r.ptm, entry)[1],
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


def input_fidelities(runs, entry, decode="correct"):
    """Runs x cardinal inputs: fidelity of each output state with the ideal output (T or identity applied)."""
    gate = IGate() if is_identity(entry) else TGate()
    rows = {}
    for label, run in runs.items():
        if entry not in run.results:
            continue
        r = run.results[entry][decode]
        rows[label] = {CARDINAL_NAME[l]: (1 + float(np.dot(st.bloch, bloch_vector(Statevector.from_label(l).evolve(gate))))) / 2
                       for l, st in r.states.items()}
    return pd.DataFrame(rows).T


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
    """
    Change of a figure of merit with dynamical decoupling (DD run minus no-DD run), with combined errors.
    The DD run is compared with the no-DD run that shares the most entries with it (the run submitted with it, on
    the same device qubits), not with later partial runs.
    """
    d = df[df.decode == decode]
    on, off = d[d.dd], d[~d.dd]
    if on.empty or off.empty:
        raise ValueError("needs one run with and one without dynamical decoupling")
    on_run = on.run.iloc[-1]
    on = on[on.run == on_run]
    shared = {run: len(set(g.entry) & set(on.entry)) for run, g in off.groupby("run")}
    off = off[off.run == max(shared, key=shared.get)]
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


##############################
##### Circuit diagrams   #####
##############################

FIGURES_DIR = HERE / "figures" / "circuits"
MSI_PROTOCOLS = ("msi_phys", "msi_phys_distilled", "msi_steane", "msi_steane_distill_then_inject")


def experiment_circuit(protocol, label="+", basis="X", identity=False):
    """
    The circuit of one hardware experiment before transpilation: the preparation of the cardinal input `label`, the
    protocol (or nothing, for the identity baseline) and the logical `basis` readout into register "tomo". It is
    built by hardware_tomography.logical_circuits, the function submit() transpiled and sent.
    """
    return HT.logical_circuits(HT.PROTOCOLS[protocol], identity, (label,), (basis,))[(label, basis)]


def source_check(runs):
    """Per run: the circuit source files changed since it was submitted (empty = the diagrams are what ran)."""
    current = {f: HT._sha256(HT._HERE / f) for f in HT.SOURCE_FILES if (HT._HERE / f).exists()}
    rows = []
    for label, run in runs.items():
        changed = [f for f, h in run.manifest.get("source_sha256", {}).items() if current.get(f) != h]
        rows.append({"run": label, "source files changed since submission": ", ".join(changed) or "none"})
    return pd.DataFrame(rows).set_index("run")


def draw(circuit, fold=60, scale=0.7, title=None, filename=None, style="iqp"):
    """
    Matplotlib diagram of a circuit (Qiskit's mpl drawer). fold: gates per row before wrapping (-1: no wrapping).
    filename: also saved as figures/circuits/<filename>.pdf (vector, for the write-up) and .png.
    """
    fig = circuit.draw("mpl", fold=fold, scale=scale, style=style)
    if title:
        fig.axes[0].set_title(title, loc="left", fontsize=13)
    if filename:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES_DIR / f"{filename}.{ext}", bbox_inches="tight", dpi=200)
    return fig


def _msi():
    import MagicStateInjection as MSI
    return MSI


def injection_gadget(dagger=False):
    """The injection gadget alone: |A> = H, T on the ancilla, then MSI.inject_t (CNOT, measure, conditional S)."""
    from qiskit import AncillaRegister, ClassicalRegister, QuantumCircuit, QuantumRegister
    MSI = _msi()
    q, a, c = QuantumRegister(1, "ψ"), AncillaRegister(1, "a"), ClassicalRegister(1, "m")
    qc = QuantumCircuit(q, a, c)
    MSI.prepare_magic_state(qc, a[0])
    QuantumCircuit.barrier(qc)
    MSI.inject_t(qc, q[0], a[0], c[0], dagger=dagger)
    return qc


def distillation_factory():
    """The 15-to-1 factory alone (MSI.append_distillation): 4 check qubits, 1 injection qubit, output qubit 'out'."""
    from qiskit import QuantumCircuit, QuantumRegister
    out = QuantumRegister(1, "out")
    qc = QuantumCircuit(out)
    _msi().append_distillation(qc, out[0])
    return qc


def steane_encoder():
    """The (non-fault-tolerant) Steane encoder of the injection protocols; its input state sits on qubit STEANE_INPUT."""
    from qiskit import QuantumCircuit, QuantumRegister
    MSI = _msi()
    block = QuantumRegister(7, "q")
    qc = QuantumCircuit(block)
    MSI._append_steane_encoder(qc, block)
    return qc


def steane_magic_state():
    """Non-FT logical magic state |A_L>: H, T on the encoder's input qubit, then the encoder."""
    from qiskit import QuantumCircuit, QuantumRegister
    block = QuantumRegister(7, "magic")
    qc = QuantumCircuit(block)
    _msi().steane_inject_magic_state(qc, block)
    return qc


def steane_t_gadget():
    """Logical T gadget: transversal CNOT data -> magic, transversal Z readout, decoded logical S (transversal S^dagger)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    data, magic, m = QuantumRegister(7, "data"), QuantumRegister(7, "magic"), ClassicalRegister(7, "m")
    qc = QuantumCircuit(data, magic, m)
    _msi().steane_t_gadget(qc, data, magic, m)
    return qc


def distillation_schedule():
    """
    The 15 rounds of the factory: round k rotates by exp(+i pi/8 Z_out Z_checks(c)) for the k-th Gray-code column c,
    which is the image of T^dagger on Reed-Muller code qubit q (the column of q in the X-check matrix). Moving from one
    column to the next takes one CNOT (the check whose bit changes) onto the output.
    """
    MSI = _msi()
    columns = MSI._gray_code_columns()
    rows, previous = [], np.zeros(4, dtype=np.uint8)
    for k, c in enumerate(columns, start=1):
        q = int(next(j for j in range(15) if np.array_equal(MSI.RM15_X_CHECKS[:, j], c)))
        toggled = [int(i) for i in np.flatnonzero(c != previous)]
        rows.append({"round": k, "column c (checks 0-3)": "".join(map(str, c)),
                     "CNOT onto output from": ", ".join(f"check {i}" for i in toggled),
                     "Reed-Muller code qubit": q,
                     "rotation": "exp(+iπ/8 · Z_out" + "".join(f" Z_chk{i}" for i in np.flatnonzero(c)) + ")"})
        previous = c
    rows.append({"round": "end", "column c (checks 0-3)": "",
                 "CNOT onto output from": ", ".join(f"check {i}" for i in np.flatnonzero(previous)) + " (undo frame)",
                 "Reed-Muller code qubit": "", "rotation": "H on checks, measure: accept iff all 0"})
    return pd.DataFrame(rows).set_index("round")


def circuit_viewer(protocols=None):
    """ipywidgets viewer: any protocol (or its identity baseline), input and readout, drawn as it was submitted."""
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from IPython.display import display

    names = protocols or list(HT.PROTOCOLS)
    protocol_w = W.Dropdown(options=[(entry_name(p), p) for p in names], description="protocol",
                            layout=W.Layout(width="420px"))
    label_w = W.Dropdown(options=[(CARDINAL_NAME[c], c) for c in CARDINAL_STATES], value="+", description="input")
    basis_w = W.ToggleButtons(options=list(LOGICAL_PAULIS), value="X", description="readout")
    identity_w = W.Checkbox(value=False, description="identity baseline (no T)")
    fold_w = W.IntSlider(value=60, min=20, max=200, step=10, description="gates/row")
    out = W.Output()

    def show(*_):
        out.clear_output(wait=True)
        with out:
            qc = experiment_circuit(protocol_w.value, label_w.value, basis_w.value, identity_w.value)
            counts = qc.count_ops()
            print(f"{qc.num_qubits} qubits, depth {qc.depth()}, "
                  + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()) if k != "barrier"))
            fig = draw(qc, fold=fold_w.value)
            display(fig)
            plt.close(fig)

    for w in (protocol_w, label_w, basis_w, identity_w, fold_w):
        w.observe(show, names="value")
    show()
    return W.VBox([W.HBox([protocol_w, identity_w]), W.HBox([label_w, basis_w]), fold_w, out])


def circuit_resources(runs, protocols=MSI_PROTOCOLS, label="+", basis="X"):
    """
    Size of each experiment before transpilation (one input and readout; the protocol part is the same for all) and
    after transpilation to the device (largest of the 18 tomography circuits, from the most recent run with it).
    """
    rows = []
    for p in protocols:
        run = next(r for r in reversed(list(runs.values())) if p in r.manifest["entries"])   # most recent run with p
        qc = experiment_circuit(p, label, basis)
        ops = qc.count_ops()

        def count(circuit, names):
            total = 0
            for instruction in circuit.data:
                if instruction.operation.name == "if_else":
                    total += sum(count(b, names) for b in instruction.operation.blocks if b is not None)
                elif instruction.operation.name in names:
                    total += 1
            return total

        info = run.manifest["entries"][p]
        rows.append({"protocol": entry_name(p), "qubits": qc.num_qubits,
                     "T/T† gates": count(qc, {"t", "tdg"}), "CCZ": count(qc, {"ccz"}),
                     "measurements": ops.get("measure", 0),
                     "conditional blocks": ops.get("if_else", 0), "resets": ops.get("reset", 0), "depth": qc.depth(),
                     "device: qubits": len(info["layout"]), "device: 2q gates": max(info["two_qubit_gates"]),
                     "device: depth": max(info["depth"])})
    return pd.DataFrame(rows).set_index("protocol")
