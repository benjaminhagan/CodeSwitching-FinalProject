"""
Logical process tomography of every T-gate protocol on IBM hardware, and the same pipeline offline.

Protocols (PROTOCOLS; each also has an identity baseline: the same preparation without the T gate)
    cs_nonft                        T by code switching, CodeSwitching.LogicalCircuit (non-FT switches)
    cs_ft                           T by fault-tolerant code switching as originally implemented,
                                    CodeSwitchingFT.LogicalCircuitFT, built with QPULogicalCircuitFT (flattened
                                    switch_steane_to_tot_ibm) and post-selected with cs_ft_postselect. Without noise
                                    only 1/8 of the shots are kept (CS_FT_SWITCH_FIX.md, bug 1)
    cs_ft_revised                   the same with CodeSwitchingFT.LogicalCircuitFTRevised (both fixes of
                                    CS_FT_SWITCH_FIX.md), built with QPULogicalCircuitFTRevised
    cs_ft_standard                  the standard procedure of LogicalCircuitFT as it is now: nested switch (with
                                    qubits 7-9 prepared), output left in [[10,1,2]] and read out there; post-selected
                                    with cs_ft_tot_postselect. Its baseline is the switch alone (no T)
    msi_phys                        T by magic-state injection on a bare qubit, |A> = H, T
    msi_phys_distilled              same, |A> from the 15-to-1 factory
    msi_steane                      logical T on the Steane code, non-FT injected |A_L>, decoded FT gadget
    msi_steane_distill_then_inject  experiment B: physical 15-to-1, then the non-FT encoder, then the same gadget
The Steane T with a *delivered* distilled state (MagicStateInjection.ft_magic_state) is simulation only: its
`initialize` has no hardware counterpart. It is not in PROTOCOLS.

Workflow (see HARDWARE_TOMOGRAPHY.md)
    import hardware_tomography as HT
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(instance="EE514")
    backend = service.backend("ibm_chicago")
    run_dir = HT.submit(HT.PROTOCOLS, backend, shots=4000, out_dir="hardware_runs", dry_run=True)  # transpile only
    run_dir = HT.submit(HT.PROTOCOLS, backend, shots=4000, out_dir="hardware_runs")                # submits jobs
    HT.collect(run_dir, service)            # fetch finished jobs into counts.json (rerun until all are done)
    results = HT.reconstruct(run_dir)       # {entry: {decode: ProcessTomographyResult}}
    HT.summary(results)

Every protocol is one job of 18 circuits (6 cardinal inputs x 3 logical readouts), all transpiled with the same
initial layout, submitted inside one Batch. manifest.json (written before and after every submission) records the
job ids, layouts, circuit statistics, the backend calibration time and SHA-256 hashes of the source files; the
circuits are rebuilt from the factories when the counts are reconstructed.

`python hardware_tomography.py selftest` runs the whole pipeline offline: circuits transpiled to the Nighthawk
target, executed without noise by SamplerV2 in local mode; every protocol must give process fidelity 1.
Without noise the original cs_ft keeps 1/8 of its shots, every other protocol all of them.
"""
from __future__ import annotations

import os

# Parallel transpilation to the 120-qubit device can hang (seen in Tomography_Demo.ipynb and while validating this
# module). Set before qiskit is imported; pass managers are also run with num_processes=1.
os.environ.setdefault("QISKIT_PARALLEL", "FALSE")

import datetime
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import IGate, TGate
from qiskit.transpiler import generate_preset_pass_manager

import MagicStateInjection as MSI
from CodeSwitching import LogicalCircuit
from CodeSwitchingFT import LogicalCircuitFT, LogicalCircuitFTRevised
from LogicalTomography import (CARDINAL_STATES, DECODE_MODES, LOGICAL_PAULIS, LogicalCode, LogicalProcessTomography,
                               LogicalStateTomography)

SEED = 11
SOURCE_FILES = ("CodeSwitching.py", "CodeSwitchingFT.py", "LogicalTomography.py", "MagicStateInjection.py",
                "MWDecoder.py", "Library.py", "LogicalGeneral.py", "hardware_tomography.py")
_HERE = Path(__file__).resolve().parent

# LogicalCircuitFT.encode names the Y eigenstates "+i" / "-i"; LogicalTomography uses Qiskit's "r" / "l"
FT_LABEL = {"0": "0", "1": "1", "+": "+", "-": "-", "r": "+i", "l": "-i"}


#############################
##### Circuit factories #####
#############################

def cs_nonft_circuit(label, apply_t=True):
    """
    Logical cardinal state in the Steane code (CodeSwitching.LogicalCircuit), then the code-switched T. The input is
    prepared by LogicalCircuit.encode's cardinal initialization (a physical rotation of the encoded qubit before the
    encoder), not by logical H / S gates after encoding.
    """
    lc = LogicalCircuit()
    lc.encode("steane", initial_state=FT_LABEL[label])
    if apply_t:
        lc.t()
    return lc


class QPULogicalCircuitFT(LogicalCircuitFT):
    """
    LogicalCircuitFT whose Steane -> [[10,1,2]] switch is the flattened switch_steane_to_tot_ibm.

    IBM dynamic circuits do not run the nested conditionals of switch_steane_to_tot. t(), tdg() and
    h(stay_in_steane=False) call self.switch_steane_to_tot, so they use the hardware-compatible switch here, while
    LogicalCircuitFT itself keeps its routing.
    """

    def switch_steane_to_tot(self):
        self.switch_steane_to_tot_ibm()


class QPULogicalCircuitFTRevised(LogicalCircuitFTRevised):
    """LogicalCircuitFTRevised routed through its flattened switch_steane_to_tot_ibm, as QPULogicalCircuitFT."""

    def switch_steane_to_tot(self):
        self.switch_steane_to_tot_ibm()


def cs_ft_circuit(label, apply_t=True, qpu=True, revised=False):
    """
    Logical cardinal state in the Steane code (LogicalCircuitFT.encode), then the fault-tolerant code-switched T.
    revised=False: the original LogicalCircuitFT; revised=True: LogicalCircuitFTRevised.
    """
    classes = {(True, False): QPULogicalCircuitFT, (False, False): LogicalCircuitFT,
               (True, True): QPULogicalCircuitFTRevised, (False, True): LogicalCircuitFTRevised}
    lc = classes[qpu, revised]()
    lc.encode("steane", initial_state=FT_LABEL[label])
    if apply_t:
        lc.t(stay_in_tot=False)   # T round trip, back to Steane (explicit: CodeSwitchingFT's default became True)
    return lc


def cs_ft_postselect(registers, circuit):
    """
    Post-selection of a LogicalCircuitFT circuit that ends in the Steane code: before any switch, or after a T round
    trip (lc.t()). Same rule as LogicalCircuitFT.get_logical_counts(counts, totsteane_ps=True), on the bits that are
    left after the round trip (the second switch overwrites c_det[0:6] and c_flag of the first):
      c_t    - with lc.pre_T_check(): both checks must read 0
      c_ev   - with a Z-basis input ("0" or "1"): the encoding verification must equal the input
      c_flag - the flags of the flagged Steane gauge measurement must read 0
      c_aux  - LogicalCircuitFTRevised only: the two auxiliary checks of the Steane -> [[10,1,2]] switch must read 0
      c_det  - c_det[0:3] (Steane X gauges, ancilla) must equal c_det[3:6] (X readout of qubits 7-9): their product
               is an X stabilizer of the [[10,1,2]] code, so a mismatch is a detected Z error
    registers: {register name: bit string, bit 0 last} (LogicalStateTomography postselect interface).
    """
    if getattr(circuit, "use_t_check", False) and "1" in registers["c_t"]:
        return False
    initial_state = getattr(circuit, "initial_state", None)
    if initial_state is not None and registers["c_ev"] != initial_state:
        return False
    if "1" in registers["c_flag"]:
        return False
    if "1" in registers.get("c_aux", ""):   # LogicalCircuitFTRevised (CS_FT_SWITCH_FIX.md, fix 2)
        return False
    det = registers["c_det"][::-1]  # det[i] = bit i
    return det[0:3] == det[3:6]


class QPULogicalCircuitFTStandard(LogicalCircuitFT):
    """
    The standard LogicalCircuitFT procedure in a form IBM hardware runs: its nested switch_steane_to_tot (rejected by
    IBM, error 1524: nested conditionals) is replaced by CodeSwitchingFT's flattened switch_steane_to_tot_ibm, which
    prepares qubits 7-9 itself (reset, H) since the 2026-12-17 12:52 pull. t() keeps its defaults.
    """

    def switch_steane_to_tot(self):
        self.switch_steane_to_tot_ibm()


def cs_ft_standard_circuit(label, apply_t=True, qpu=True):
    """
    The standard FT code-switched T of CodeSwitchingFT.LogicalCircuitFT, unchanged: encode in Steane, then t() with its
    defaults, i.e. the nested switch_steane_to_tot (qubits 7-9 reset and put in |+>) and stay_in_tot=True: the output
    stays in the [[10,1,2]] code and is read out there. apply_t=False gives the switch alone (logical identity), the
    baseline that isolates the transversal T layer. qpu=True (hardware): QPULogicalCircuitFTStandard.
    """
    lc = (QPULogicalCircuitFTStandard if qpu else LogicalCircuitFT)()
    lc.encode("steane", initial_state=FT_LABEL[label])
    if apply_t:
        lc.t()
    else:
        lc.switch_steane_to_tot()
    return lc


def cs_ft_tot_postselect(registers, circuit):
    """
    Post-selection of a LogicalCircuitFT circuit that ends in the [[10,1,2]] code (one Steane -> [[10,1,2]] switch),
    the rule of LogicalCircuitFT.get_logical_counts(counts, steanetot_ps=True):
      c_t    - with lc.pre_T_check(): both checks must read 0
      c_ev   - with a Z-basis input ("0" or "1"): the encoding verification must equal the input
      c_flag - the switch's two auxiliary checks (c_flag[0:2], not overwritten: there is no switch back) must read 0
    """
    if getattr(circuit, "use_t_check", False) and "1" in registers["c_t"]:
        return False
    initial_state = getattr(circuit, "initial_state", None)
    if initial_state is not None and registers["c_ev"] != initial_state:
        return False
    return "1" not in registers["c_flag"]


@dataclass(frozen=True)
class Protocol:
    name: str
    description: str
    tomography: LogicalStateTomography
    factory: Callable  # factory(label, apply_t) -> circuit

    def circuit(self, label, identity=False):
        return self.factory(label, apply_t=not identity)


_STEANE_TOMO = LogicalStateTomography(MSI.STEANE, data_qubits=range(7))
_STEANE_FT_TOMO = LogicalStateTomography(MSI.STEANE, data_qubits=range(7), postselect=cs_ft_postselect)
_PHYSICAL_TOMO = LogicalStateTomography(MSI.PHYSICAL_CODE, data_qubits=[0])
_TOT_FT_TOMO = LogicalStateTomography(LogicalCode.ten_one_two(), data_qubits=range(10), postselect=cs_ft_tot_postselect)

PROTOCOLS = {p.name: p for p in (
    Protocol("cs_nonft", "T by code switching (non-FT switches)", _STEANE_TOMO, cs_nonft_circuit),
    Protocol("cs_ft", "T by FT code switching, original implementation (flattened switch, post-selected)",
             _STEANE_FT_TOMO, cs_ft_circuit),
    Protocol("cs_ft_revised", "T by FT code switching, revised implementation (flattened switch, post-selected)",
             _STEANE_FT_TOMO, lambda label, apply_t=True: cs_ft_circuit(label, apply_t=apply_t, revised=True)),
    Protocol("cs_ft_standard", "T by FT code switching, standard LogicalCircuitFT (nested switch, stays in [[10,1,2]])",
             _TOT_FT_TOMO, cs_ft_standard_circuit),
    Protocol("msi_phys", "T by injection on a bare qubit, |A> = H, T", _PHYSICAL_TOMO,
             lambda label, apply_t=True: MSI.physical_t_circuit(label, apply_t=apply_t)),
    Protocol("msi_phys_distilled", "T by injection on a bare qubit, |A> from 15-to-1", _PHYSICAL_TOMO,
             lambda label, apply_t=True: MSI.physical_t_circuit(label, apply_t=apply_t, distilled=True)),
    Protocol("msi_steane", "Steane T by injection, non-FT injected |A_L>", _STEANE_TOMO,
             lambda label, apply_t=True: MSI.steane_t_circuit(label, apply_t=apply_t)),
    Protocol("msi_steane_distill_then_inject", "Steane T by injection, physical 15-to-1 then encoder (B)",
             _STEANE_TOMO, lambda label, apply_t=True: MSI.steane_t_circuit(label, apply_t=apply_t,
                                                                           magic="distill_then_inject")),
)}

# Identity baselines: the preparation alone. Protocols that share a preparation share a baseline (the two cs_ft
# versions encode identically and differ only in the switch).
BASELINE_OF = {"cs_nonft": "cs_nonft", "cs_ft": "cs_ft", "cs_ft_revised": "cs_ft", "cs_ft_standard": "cs_ft_standard", "msi_phys": "msi_phys", "msi_phys_distilled": "msi_phys",
               "msi_steane": "msi_steane", "msi_steane_distill_then_inject": "msi_steane"}


def entries(protocol_names, baselines=True):
    """[(entry name, protocol name, identity?)]: one entry per protocol, plus one per distinct identity baseline."""
    out = [(name, name, False) for name in protocol_names]
    if baselines:
        for base in dict.fromkeys(BASELINE_OF[name] for name in protocol_names):
            out.append((f"{base}:identity", base, True))
    return out


def logical_circuits(protocol, identity=False, labels=CARDINAL_STATES, bases=LOGICAL_PAULIS):
    """{(label, Pauli): measurement circuit} of one protocol (or of its identity baseline)."""
    return {(label, p): protocol.tomography.measurement_circuit(protocol.circuit(label, identity), p)
            for label in labels for p in bases}


##########################
##### Execution      #####
##########################

def pass_manager(backend, optimization_level=2, seed=SEED, initial_layout=None):
    return generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                        seed_transpiler=seed, initial_layout=initial_layout)


def transpile_fixed_layout(circuits, backend, optimization_level=2, seed=SEED):
    """
    Transpile circuits that differ only in their single-qubit preparation/readout with one shared initial layout,
    chosen on the first circuit, so that every input and readout of a protocol runs on the same device qubits.
    Returns (transpiled circuits, layout as a list: virtual qubit -> device qubit).
    """
    circuits = list(circuits)
    reference = pass_manager(backend, optimization_level, seed).run(circuits[0], num_processes=1)
    layout = reference.layout.initial_index_layout(filter_ancillas=True)
    pm = pass_manager(backend, optimization_level, seed, initial_layout=layout)
    return pm.run(circuits, num_processes=1), [int(q) for q in layout]


def add_dynamical_decoupling(circuits, backend):
    """
    X-X dynamical decoupling inserted in the idle windows of transpiled circuits, mid-circuit measurements and
    feed-forward included. The runtime option dynamical_decoupling refuses dynamic circuits, so the sequences are
    added here with the dynamic-circuit scheduling passes of qiskit_ibm_runtime (ALAP schedule with the backend's
    dynamic-circuit durations). X-X because x is a native gate of the device and y is not.
    """
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import PassManager
    from qiskit_ibm_runtime.transpiler.passes.scheduling import (ALAPScheduleAnalysis,
                                                                 DynamicCircuitInstructionDurations,
                                                                 PadDynamicalDecoupling)
    durations = DynamicCircuitInstructionDurations.from_backend(backend)
    out = []
    for circuit in circuits:
        # Pulses only on the qubits the circuit uses. schedule_idle_qubits=True: without it the padder fails on the
        # conditional blocks of the cs_ft circuits ("bad instruction dimensions"); with `qubits` restricted it adds
        # nothing to the unused device qubits.
        active = sorted({circuit.find_bit(q).index for instruction in circuit.data for q in instruction.qubits
                         if instruction.operation.name != "barrier"})
        pm = PassManager([ALAPScheduleAnalysis(durations),
                          PadDynamicalDecoupling(durations, [XGate(), XGate()], qubits=active,
                                                 schedule_idle_qubits=True,
                                                 pulse_alignment=backend.target.pulse_alignment or 1)])
        out.append(pm.run(circuit))
    return out


def counts_from_pub(pub_result, circuit):
    """Qiskit-style counts (registers space-separated, last-added first) from one SamplerV2 pub result."""
    registers = [getattr(pub_result.data, creg.name).get_bitstrings() for creg in reversed(circuit.cregs)]
    return dict(Counter(" ".join(bits) for bits in zip(*registers)))


def sampler_executor(backend, optimization_level=2, seed=SEED, sampler_options=None):
    """
    An `executor` for LogicalStateTomography.measure / LogicalProcessTomography.measure / average_gate_fidelity:
    transpiles to `backend` and runs with SamplerV2 (backend: an IBM backend, a fake backend or an AerSimulator).
    One job per call; for full hardware runs prefer submit(), which sends one job per protocol and saves everything.
    """
    from qiskit_ibm_runtime import SamplerV2

    def run(circuits, shots=4096, seed=None):
        circuits = list(circuits)
        isa, _ = transpile_fixed_layout(circuits, backend, optimization_level, SEED if seed is None else seed)
        sampler = SamplerV2(mode=backend, options=sampler_options or {})
        result = sampler.run(isa, shots=shots).result()
        return [counts_from_pub(pub, circuit) for pub, circuit in zip(result, circuits)]
    return run


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_ibm_backend(backend):
    try:
        from qiskit_ibm_runtime import IBMBackend
        return isinstance(backend, IBMBackend)
    except ImportError:
        return False


def _two_qubit_count(circuit):
    count = 0
    for instruction in circuit.data:
        if instruction.operation.name == "if_else":
            count += sum(_two_qubit_count(block) for block in instruction.operation.blocks if block is not None)
        elif instruction.operation.num_qubits == 2 and instruction.operation.name not in ("barrier",):
            count += 1
    return count


def submit(protocol_names, backend, shots=4000, out_dir="hardware_runs", baselines=True, labels=CARDINAL_STATES,
           bases=LOGICAL_PAULIS, optimization_level=2, seed=SEED, sampler_options=None, dry_run=False, tag="",
           dynamical_decoupling=False):
    """
    Transpile and submit one SamplerV2 job per protocol (and per identity baseline) inside one Batch.

    protocol_names: names from PROTOCOLS. labels/bases restrict the circuits (e.g. labels=("+",), bases=("X",) for a
    smoke test; process tomography needs all six labels and three bases). dry_run=True only transpiles and writes the
    manifest (circuit statistics, layouts), so the cost can be checked before anything is sent.
    dynamical_decoupling=True pads the transpiled circuits with X-X sequences (add_dynamical_decoupling); the
    layouts are the same as without it.
    Returns the run directory. Local backends (fake backends, AerSimulator) run immediately and their counts are
    written at once.
    """
    from qiskit_ibm_runtime import Batch, SamplerV2

    protocol_names = list(protocol_names)
    for name in protocol_names:
        if name not in PROTOCOLS:
            raise ValueError(f"Unknown protocol '{name}'")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir) / f"{stamp}_{backend.name}{'_' + tag if tag else ''}{'_dryrun' if dry_run else ''}"
    run_dir.mkdir(parents=True, exist_ok=False)

    calibration = None
    try:
        calibration = str(backend.properties().last_update_date)
    except Exception:
        pass
    manifest = {"backend": backend.name, "created": stamp, "shots": shots, "labels": list(labels), "bases": list(bases),
                "optimization_level": optimization_level, "seed_transpiler": seed, "sampler_options": sampler_options,
                "calibration": calibration, "dry_run": dry_run,
                "dynamical_decoupling": "X-X, add_dynamical_decoupling" if dynamical_decoupling else None,
                "source_sha256": {f: _sha256(_HERE / f) for f in SOURCE_FILES if (_HERE / f).exists()},
                "entries": {}}
    manifest_path = run_dir / "manifest.json"

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=1))

    prepared = []
    for entry, name, identity in entries(protocol_names, baselines):
        circuits = logical_circuits(PROTOCOLS[name], identity, labels, bases)
        isa, layout = transpile_fixed_layout(circuits.values(), backend, optimization_level, seed)
        if dynamical_decoupling:
            isa = add_dynamical_decoupling(isa, backend)
        manifest["entries"][entry] = {
            "protocol": name, "identity": identity, "order": [list(k) for k in circuits], "layout": layout,
            "job_id": None, "status": "transpiled",
            "two_qubit_gates": [_two_qubit_count(c) for c in isa], "depth": [c.depth() for c in isa],
            "measurements": [c.count_ops().get("measure", 0) for c in isa]}
        prepared.append((entry, isa))
        save()
    if dry_run:
        return run_dir

    local = not _is_ibm_backend(backend)
    counts = {}
    if local:
        sampler = SamplerV2(mode=backend, options=sampler_options or {})
        for entry, isa in prepared:
            result = sampler.run(isa, shots=shots).result()
            info = manifest["entries"][entry]
            circuits = logical_circuits(PROTOCOLS[info["protocol"]], info["identity"], labels, bases)
            counts[entry] = [counts_from_pub(pub, circ) for pub, circ in zip(result, circuits.values())]
            info["status"] = "DONE (local)"
        (run_dir / "counts.json").write_text(json.dumps(counts))
        save()
        return run_dir

    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch, options=sampler_options or {})
        for entry, isa in prepared:
            job = sampler.run(isa, shots=shots)
            manifest["entries"][entry].update(job_id=job.job_id(), status="submitted")
            save()
    return run_dir


def collect(run_dir, service):
    """Fetch every finished job of a run into counts.json. Returns {entry: status}; rerun until all are DONE."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts_path = run_dir / "counts.json"
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    statuses = {}
    for entry, info in manifest["entries"].items():
        if entry in counts:
            statuses[entry] = "DONE"
            continue
        if info["job_id"] is None:
            statuses[entry] = info["status"]
            continue
        job = service.job(info["job_id"])
        status = str(job.status())
        statuses[entry] = status
        if status == "DONE":
            circuits = logical_circuits(PROTOCOLS[info["protocol"]], info["identity"], manifest["labels"],
                                        manifest["bases"])
            counts[entry] = [counts_from_pub(pub, circ) for pub, circ in zip(job.result(), circuits.values())]
            counts_path.write_text(json.dumps(counts))
        info["status"] = status
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return statuses


def reconstruct(run_dir, modes=DECODE_MODES):
    """
    {entry: {decode: ProcessTomographyResult}} from a run's counts.json (needs all six labels and three bases).
    Post-selection (ps_ registers, cs_ft_postselect) is applied here, so the raw counts stay untouched.
    """
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = json.loads((run_dir / "counts.json").read_text())
    current = {f: _sha256(_HERE / f) for f in SOURCE_FILES if (_HERE / f).exists()}
    changed = [f for f, h in manifest.get("source_sha256", {}).items() if current.get(f) != h]
    if changed:
        print(f"note: {changed} changed since this run was submitted; circuits are rebuilt from the current code")

    results = {}
    for entry, entry_counts in counts.items():
        info = manifest["entries"][entry]
        protocol = PROTOCOLS[info["protocol"]]
        circuits = logical_circuits(protocol, info["identity"], manifest["labels"], manifest["bases"])
        data = {}
        for (label, p), circuit, c in zip(circuits, circuits.values(), entry_counts):
            data.setdefault(label, {})[p] = protocol.tomography.marginal(c, circuit)
        process = LogicalProcessTomography(protocol.tomography)
        results[entry] = {mode: process.reconstruct(data, decode=mode) for mode in modes}
    return results


def summary(results, modes=("raw", "detect", "correct")):
    """Print and return one row per entry and decode mode: process / average gate fidelity, acceptance, linearity."""
    rows = []
    print(f"{'entry':40s} {'decode':8s} {'F_process':>16s} {'F_avg':>16s} {'F_phys':>7s} {'kept':>6s} {'chi2/6':>7s}")
    for entry, by_mode in results.items():
        gate = IGate() if entry.endswith(":identity") else TGate()
        for mode in modes:
            if mode not in by_mode:
                continue
            r = by_mode[mode]
            if np.isnan(r.ptm).any():
                print(f"{entry:40s} {mode:8s} (a basis had every shot rejected)")
                continue
            F, F_err = r.process_fidelity(gate)
            A, A_err = r.average_gate_fidelity(gate)
            kept = float(np.mean(list(r.acceptance.values())))
            chi2 = r.linearity_chi2[0]
            row = dict(entry=entry, decode=mode, F_process=F, F_process_err=F_err, F_avg=A, F_avg_err=A_err,
                       F_process_physical=r.process_fidelity_physical(gate), acceptance=kept, linearity_chi2=chi2)
            rows.append(row)
            print(f"{entry:40s} {mode:8s} {F:8.4f}+-{F_err:.4f} {A:8.4f}+-{A_err:.4f} "
                  f"{row['F_process_physical']:7.4f} {kept:6.3f} {chi2:7.1f}")
    return rows


##########################
##### Self-test      #####
##########################

# Fraction of shots kept without noise: the original cs_ft keeps 1/8 (CS_FT_SWITCH_FIX.md, bug 1); all others keep all
NOISELESS_ACCEPTANCE = {"cs_ft": 1 / 8}


def selftest(shots=200):
    """
    The whole pipeline offline: transpile every protocol and baseline to the Nighthawk target, run them without
    noise with SamplerV2 in local mode, reconstruct, and require process fidelity 1 and the noiseless acceptance
    (NOISELESS_ACCEPTANCE: 1 except for the original cs_ft).
    (submit() with a simulator as `backend` would transpile to the simulator, so the steps are run by hand here.)
    """
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeNighthawk

    target_backend, simulator = FakeNighthawk(), AerSimulator()
    results, ok = {}, True
    for entry, name, identity in entries(PROTOCOLS):
        protocol = PROTOCOLS[name]
        circuits = logical_circuits(protocol, identity)
        isa, layout = transpile_fixed_layout(circuits.values(), target_backend)
        result = SamplerV2(mode=simulator).run(isa, shots=shots).result()
        data = {}
        for (label, p), circuit, pub in zip(circuits, circuits.values(), result):
            data.setdefault(label, {})[p] = protocol.tomography.marginal(counts_from_pub(pub, circuit), circuit)
        r = LogicalProcessTomography(protocol.tomography).reconstruct(data, decode="correct")
        gate = IGate() if identity else TGate()
        F, err = r.process_fidelity(gate)
        kept = float(np.mean(list(r.acceptance.values())))
        expected = 1.0 if identity else NOISELESS_ACCEPTANCE.get(name, 1.0)
        tolerance = 0.0 if expected == 1.0 else 5 * np.sqrt(expected * (1 - expected) / (shots * len(circuits)))
        passed = abs(F - 1) <= max(5 * err, 1e-9) and abs(kept - expected) <= tolerance
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'} {entry:40s} F_process = {F:.4f} +- {err:.4f}  kept {kept:.3f}  "
              f"layout {layout[:4]}...  max 2q gates {max(_two_qubit_count(c) for c in isa)}", flush=True)
        results[entry] = r
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return ok


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(0 if selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 200) else 1)
    print(__doc__)
