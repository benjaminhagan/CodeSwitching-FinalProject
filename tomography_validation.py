"""Validation of LogicalTomography against the code-switching logical circuit.

 1. Readout plans for both codes (bases, signs, number of checks) and the qubit-map handling.
 2. Noiseless: tomography of the six logical cardinal states, with and without the code-switched T,
    for both readout methods and all decode modes. Every fidelity must be 1 within shot noise.
 3. Negative controls: wrong target state; a physical Pauli error injected right before readout
    (raw readout must fail, "correct" must recover, "detect" must reject the shots).
 4. Depolarizing noise: average T-gate fidelity vs the identity (SPAM) baseline per decode mode.
"""
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import IGate, TGate, TdgGate
from qiskit.quantum_info import Statevector
from qiskit_aer.noise import NoiseModel, depolarizing_error

from CodeSwitching import LogicalCircuit
from LogicalTomography import (CARDINAL_STATES, LogicalCode, LogicalStateTomography, average_gate_fidelity)

SHOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
MODES = ("raw", "detect", "correct")


def prepare(label, apply_t=False):
    """Logical cardinal state in the Steane code, optionally followed by the code-switched T."""
    lc = LogicalCircuit()
    lc.encode("steane", initial_state=1 if label in "1-" else 0)
    if label in "+-rl":
        lc.h()
    if label == "r":
        lc.s()
    if label == "l":
        lc.sdg()
    if apply_t:
        lc.t()
    return lc


if __name__ == "__main__":
    print("=== 1. Readout plans ===")
    for code in (LogicalCode.steane(), LogicalCode.ten_one_two()):
        print(f"[{code.name}] n={code.n}")
        for plan in LogicalStateTomography(code).plans.values():
            print("   ", plan.describe())

    steane = LogicalCode.steane()
    tomos = {m: LogicalStateTomography(steane, data_qubits=range(7), method=m) for m in ("transversal", "ancilla")}

    print(f"\n=== 2. Noiseless, {SHOTS} shots per basis: min over the six cardinal states of F ===")
    worst = 1.0
    for gate_name, gate, apply_t in (("identity", IGate(), False), ("T (code switching)", TGate(), True)):
        for method, tomo in tomos.items():
            res = average_gate_fidelity(tomo, lambda l: prepare(l, apply_t), gate, shots=SHOTS,
                                        decode=MODES if method == "transversal" else "raw", seed=7)
            for mode, r in res.items():
                fmin = min(f for f, _ in r["states"].values())
                worst = min(worst, fmin)
                print(f"  {gate_name:20s} {method:11s} {mode:8s} F_avg={r['average'][0]:.4f} +- {r['average'][1]:.4f}  "
                      f"F_min={fmin:.4f}  acceptance={r['acceptance']:.3f}")
    print("  PASS" if worst > 1 - 5 / np.sqrt(SHOTS) else "  FAIL", f"(worst state fidelity {worst:.4f})")

    print("\n=== 3. Negative controls ===")
    tomo = tomos["transversal"]
    res = average_gate_fidelity(tomo, lambda l: prepare(l, True), TdgGate(), shots=SHOTS, seed=7)
    print(f"  T circuit scored against T-dagger: F_avg={res['correct']['average'][0]:.4f}  (expect 2/3: T and T-dagger differ by S)")
    lc = prepare("+", apply_t=True)
    QuantumCircuit.y(lc, 5)  # physical Y on data qubit 5 (in the X_L and Z_L readout supports): flips its X- and Z-basis outcome
    data = tomo.measure(lc, shots=SHOTS, seed=7)
    target = Statevector.from_label("+").evolve(TGate())
    for mode in MODES:
        r = tomo.reconstruct(data, decode=mode)
        f = r.fidelity(target)[0]
        print(f"  Y error on qubit 5, {mode:8s}: bloch={np.round(r.bloch, 3)}  F={f:.4f}  acceptance={np.round(r.acceptance, 2)}")

    print("\n=== 4. Depolarizing noise (1q p=1e-4, 2q p=1e-3) ===")
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(1e-4, 1), ["h", "x", "y", "z", "s", "sdg", "t", "tdg"])
    noise.add_all_qubit_quantum_error(depolarizing_error(1e-3, 2), ["cx", "cy", "cz"])
    for gate_name, gate, apply_t in (("identity", IGate(), False), ("T (code switching)", TGate(), True)):
        res = average_gate_fidelity(tomo, lambda l: prepare(l, apply_t), gate, shots=SHOTS, decode=MODES,
                                    noise_model=noise, seed=7)
        for mode, r in res.items():
            print(f"  {gate_name:20s} {mode:8s} F_avg={r['average'][0]:.4f} +- {r['average'][1]:.4f}  acceptance={r['acceptance']:.3f}")
