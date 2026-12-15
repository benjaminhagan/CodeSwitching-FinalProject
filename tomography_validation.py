"""Validation of LogicalTomography against the code-switching logical circuit.

 1. Readout plans for both codes (bases, signs, number of checks) and the qubit-map handling.
 2. Noiseless: tomography of the six logical cardinal states, with and without the code-switched T,
    for both readout methods and all decode modes. Every fidelity must be 1 within shot noise.
 3. Negative controls: wrong target state; a physical Pauli error injected right before readout
    (raw readout must fail, "correct" must recover, "detect" must reject the shots).
 4. Depolarizing noise: average T-gate fidelity vs the identity (SPAM) baseline per decode mode.
 5. Process tomography, noiseless: the reconstructed Pauli transfer matrix (PTM) of the identity and of
    the code-switched T must match the ideal one, the process fidelity must be 1 within shot noise, and
    the average gate fidelity from the PTM must equal the mean output-state fidelity of the same shots
    (the quantity average_gate_fidelity computes).
 6. Process tomography, negative controls: T scored against T-dagger (expect 1/2), a physical Pauli
    error before readout, and a deliberately non-linear "process" that the linearity check must flag.
 7. Process tomography with depolarizing noise: process fidelity vs the identity (SPAM) baseline.
"""
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import IGate, TGate, TdgGate
from qiskit.quantum_info import Statevector
from qiskit_aer.noise import NoiseModel, depolarizing_error

from CodeSwitching import LogicalCircuit
from LogicalTomography import (CARDINAL_STATES, LogicalCode, LogicalProcessTomography, LogicalStateTomography,
                               average_gate_fidelity, pauli_transfer_matrix)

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

    process_tomo = LogicalProcessTomography(tomo)  # transversal readout of the Steane block
    GATES = (("identity", IGate(), False), ("T (code switching)", TGate(), True))

    print(f"\n=== 5. Process tomography, noiseless, {SHOTS} shots per basis per input ===")
    ok = True
    for gate_name, gate, apply_t in GATES:
        factory = lambda l: prepare(l, apply_t)
        ideal = pauli_transfer_matrix(gate)
        data = process_tomo.measure(factory, shots=SHOTS, seed=7)
        for mode in MODES:
            r = process_tomo.reconstruct(data, decode=mode)
            F, err = r.process_fidelity(gate)
            F_avg = r.average_gate_fidelity(gate)[0]
            deviation = np.abs(r.ptm - ideal).max()
            # What average_gate_fidelity computes: the mean output-state fidelity over the six inputs
            state_average = np.mean([r.states[l].fidelity(Statevector.from_label(l).evolve(gate))[0] for l in CARDINAL_STATES])
            same = np.isclose(F_avg, state_average, atol=1e-12)
            chi2, dof = r.linearity_chi2
            print(f"  {gate_name:20s} {mode:8s} F_process={F:.4f} +- {err:.4f}  max|PTM - ideal|={deviation:.4f}  "
                  f"F_avg={F_avg:.4f} (equals mean state fidelity: {same})  linearity chi2={chi2:.1f}/{dof}")
            ok = ok and same and abs(F - 1) < 5 / np.sqrt(SHOTS) and deviation < 5 / np.sqrt(SHOTS)
        if apply_t:
            print("  reconstructed PTM of T, decode=correct (rows/columns I, X, Y, Z):")
            print("   ", str(np.round(r.ptm, 3)).replace("\n", "\n    "))
            eigenvalues = np.linalg.eigvalsh(r.choi_physical.data)
            physical = eigenvalues.min() > -1e-9 and np.allclose(r.ptm_physical[0], [1, 0, 0, 0])
            print(f"  physical estimate: lowest Choi eigenvalue {eigenvalues.min():.1e}, trace preserving, "
                  f"F_process={r.process_fidelity_physical(gate):.4f}")
            ok = ok and physical
    print("  PASS" if ok else "  FAIL")

    print("\n=== 6. Process tomography, negative controls ===")
    t_factory = lambda l: prepare(l, True)
    r = process_tomo.run(t_factory, shots=SHOTS, seed=7)
    print(f"  T circuit scored against T-dagger: F_process={r.process_fidelity(TdgGate())[0]:.4f}  (expect 1/2), "
          f"F_avg={r.average_gate_fidelity(TdgGate())[0]:.4f}  (expect 2/3)")

    def t_with_error(label):
        lc = prepare(label, apply_t=True)
        QuantumCircuit.y(lc, 5)  # same physical error as in section 3
        return lc
    data = process_tomo.measure(t_with_error, shots=SHOTS, seed=7)
    for mode in ("raw", "correct"):
        r = process_tomo.reconstruct(data, decode=mode)
        print(f"  Y error on qubit 5, {mode:8s}: F_process={r.process_fidelity(TGate())[0]:.4f}  "
              f"(expect {'1/2: the X_L readout is flipped, like a logical Z after the gate' if mode == 'raw' else '1'})")
    r = process_tomo.reconstruct(data, decode="detect")
    print(f"  Y error on qubit 5, detect  : every shot rejected, PTM has NaN entries: {bool(np.isnan(r.ptm).any())}")

    # Not a linear map: T is applied to every input except |0>, so no single PTM explains the six outputs.
    # (For |0> alone T changes nothing, so the input is replaced by |1> to make the outputs inconsistent.)
    r = process_tomo.run(lambda l: prepare("1" if l == "0" else l, True), shots=SHOTS, seed=7)
    chi2, dof = r.linearity_chi2
    print(f"  input |0> replaced by |1>: linearity chi2={chi2:.0f}/{dof}  (expect >> {dof})")

    print("\n=== 7. Process tomography with depolarizing noise (1q p=1e-4, 2q p=1e-3) ===")
    for gate_name, gate, apply_t in GATES:
        data = process_tomo.measure(lambda l: prepare(l, apply_t), shots=SHOTS, noise_model=noise, seed=7)
        for mode in MODES:
            r = process_tomo.reconstruct(data, decode=mode)
            F, err = r.process_fidelity(gate)
            chi2, dof = r.linearity_chi2
            print(f"  {gate_name:20s} {mode:8s} F_process={F:.4f} +- {err:.4f}  |t|={np.linalg.norm(r.nonunital_part):.4f}  "
                  f"acceptance={np.mean(list(r.acceptance.values())):.3f}  linearity chi2={chi2:.1f}/{dof}")
