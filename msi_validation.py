"""Validation of MagicStateInjection.py: physical and Steane magic-state injection, non-FT and with 15-to-1 distillation.

 1. Physical gadget: every measurement branch gives exactly T|psi> for every cardinal input, with the injected and with
      the in-circuit distilled magic state (factory accepts with probability 1 without noise); the gadget without its S
      correction fails (negative control).
 2. 15-to-1 distillation: the closed form (weight enumerator 1 + 35 x^3 + ...) has the 35 eps^3 and 1 - 15 eps leading
      orders, and composes over rounds; the factory *circuit* with Z errors of probability eps on its input T gates
      matches the closed form (acceptance and output error, within shot noise).
 3. Steane MSI: the real-time decoded readout equals the tomography's "correct" decoder on all 128 bit strings (in
      Aer); every gadget variant is exact without noise (every branch); a delivered mixed state gives F = 1 - eps;
      fault tolerance: every single Pauli fault on the magic block before its readout is harmless with the decoded
      readout and some are harmful with the raw parity; some single faults in the non-FT injection are harmful.
 4. FT magic state: injected error 0 without noise, O(p) with noise; distilled O(p^3).
 5. Noisy end to end (Aer, p = 1e-2): the FT magic state beats non-FT injection for the logical T gate.
 6. Device model (offline FakeNighthawk): the injection transpiled to the device is exact without noise; the delivered
      state survives transpilation (ideal_delivery_executor) and is placed correctly; FT beats non-FT.

Run:  python msi_validation.py [shots]        exit code 0 only if every check passes.
"""
import os
import sys
import time

os.environ.setdefault("QISKIT_PARALLEL", "FALSE")   # parallel transpilation can hang (see Tomography_Demo.ipynb)

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import TGate
from qiskit.quantum_info import DensityMatrix, Operator, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveDensityMatrix
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error

import MagicStateInjection as MSI
from LogicalTomography import CARDINAL_STATES, LogicalStateTomography, plan_readout
from MWDecoder import decode_readout

SHOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
FAILURES = []


def check(ok, message, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {message}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(message)


def make_noise(p):
    """Uniform depolarizing model of Tomography_Demo.ipynb: p on 2-qubit gates, p/10 on 1-qubit gates, readout flips p."""
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["h", "x", "y", "z", "s", "sdg", "t", "tdg"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx", "cy", "cz"])
    noise.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return noise


def t_state(label):
    return Statevector.from_label(label).evolve(Operator(TGate()))


def final_state(circuit, qubits, shots=64, seed=1):
    """
    Noise-free: state of `qubits` at the end of `circuit`, averaged over its measurement branches, and the counts.

    The fidelity with a pure target is linear in the state, so the average has F = 1 only if every branch does.
    """
    qc = circuit.copy()
    qc.append(SaveDensityMatrix(len(qubits), label="rho"), [qc.qubits[q] for q in qubits])
    sim = AerSimulator(method="statevector")
    result = sim.run(transpile(qc, sim), shots=shots, seed_simulator=seed).result()
    return result.data(0)["rho"], result.get_counts(0)


def with_fault(circuit, index, paulis):
    """Copy of `circuit` with Pauli gates {qubit index: 'X'|'Y'|'Z'} inserted right before instruction `index`."""
    qc = circuit.copy_empty_like()
    for i, instruction in enumerate(circuit.data):
        if i == index:
            for q, p in paulis.items():
                getattr(QuantumCircuit, p.lower())(qc, qc.qubits[q])
        qc.append(instruction.operation, instruction.qubits, instruction.clbits)
    return qc


def magic_error_from_bloch(bloch):
    return (1 - (bloch[0] + bloch[1]) / np.sqrt(2)) / 2


#########################
# 1. Physical gadget
#########################

def section_physical():
    print("\n=== 1. Physical MSI ===")
    print(MSI.physical_t_circuit("0").draw(output="text", fold=120))
    for distilled in (False, True):
        worst, rejected = 1.0, 0
        for label in CARDINAL_STATES:
            state, counts = final_state(MSI.physical_t_circuit(label, distilled=distilled), [0])
            worst = min(worst, state_fidelity(state, t_state(label)))
            rejected += sum(c for key, c in counts.items() if "1" in key.split()[0]) if distilled else 0
        name = "15-to-1 distilled" if distilled else "injected (H, T)"
        check(worst > 1 - 1e-10 and rejected == 0, f"T exact on every branch and cardinal input, {name} magic state",
              f"min F = {worst:.12f}" + (", factory never rejects" if distilled else ""))

    # Negative control: without the S correction the m = 1 branch (probability 1/2) holds T^dagger|+> (F = 1/2),
    # so the branch average has F = 3/4
    q, a, c = QuantumRegister(1, "q"), QuantumRegister(1, "a"), ClassicalRegister(1, "c")
    broken = QuantumCircuit(q, a, c)
    MSI.prepare_cardinal(broken, q[0], "+")
    MSI.prepare_magic_state(broken, a[0])
    QuantumCircuit.cx(broken, q[0], a[0])
    QuantumCircuit.measure(broken, a[0], c[0])
    state, counts = final_state(broken, [0], shots=4000)
    F = state_fidelity(state, t_state("+"))
    check(F < 0.8 and abs(F - 0.75) < 0.05, "negative control: without the S correction the gate fails (F = 3/4)",
          f"F = {F:.4f}, branches {counts}")


#########################
# 2. 15-to-1 distillation
#########################

def section_distillation():
    print("\n=== 2. 15-to-1 distillation ===")
    check(list(MSI.UNDETECTED_WEIGHTS[:5]) == [1, 0, 0, 35, 105] and MSI.UNDETECTED_WEIGHTS.sum() == 2**11,
          "undetected input-error patterns are the 2^11 Hamming codewords, 35 of weight 3", str(MSI.UNDETECTED_WEIGHTS))
    acceptance, error = MSI.distillation_round(1e-4)
    check(abs(error / (35 * 1e-12) - 1) < 1e-2 and abs((1 - acceptance) / (15 * 1e-4) - 1) < 1e-2,
          "leading orders: output error 35 eps^3, acceptance 1 - 15 eps", f"eps = 1e-4: {error:.4e}, {acceptance:.6f}")
    two = MSI.distill(0.05, rounds=2)
    check(abs(two.output_error - MSI.distillation_round(MSI.distillation_round(0.05)[1])[1]) < 1e-15 and two.rounds == 2,
          "two rounds compose", f"0.05 -> {two.output_error:.3e}, {two.inputs_per_output:.0f} inputs per output")

    # The factory circuit with a Z error of probability eps after every input T gate (ideal everything else): its
    # inputs are exactly the twirled states of the closed form
    eps, shots = 0.1, max(SHOTS, 20000)
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(pauli_error([("Z", eps), ("I", 1 - eps)]), ["t"])
    out = QuantumRegister(1, "out")
    factory = QuantumCircuit(out)
    MSI.append_distillation(factory, out[0])
    # optimization_level=0: with only `t` in the noise basis, the transpiler would otherwise resynthesize H, T into
    # noise-free rz / sx gates and drop the errors
    sim = AerSimulator(noise_model=noise)

    def as_written(circuits, shots, seed=None):
        result = sim.run(transpile(circuits, sim, optimization_level=0), shots=shots, seed_simulator=seed).result()
        return [result.get_counts(i) for i in range(len(circuits))]
    result = LogicalStateTomography(MSI.PHYSICAL_CODE, data_qubits=[0]).run(factory, shots=shots, decode="raw",
                                                                             executor=as_written, seed=11)
    expected_acceptance, expected_error = MSI.distillation_round(eps)
    measured_acceptance = float(np.mean(result.acceptance))
    acceptance_err = np.sqrt(expected_acceptance * (1 - expected_acceptance) / (3 * shots))
    measured_error = magic_error_from_bloch(result.bloch)
    error_err = np.hypot(*result.bloch_stderr[:2]) / (2 * np.sqrt(2))
    check(abs(measured_acceptance - expected_acceptance) < 4 * acceptance_err,
          "factory circuit: acceptance matches the closed form",
          f"{measured_acceptance:.4f} vs {expected_acceptance:.4f} +- {acceptance_err:.4f}")
    check(abs(measured_error - expected_error) < 4 * error_err, "factory circuit: output error matches the closed form",
          f"{measured_error:.4f} vs {expected_error:.4f} +- {error_err:.4f}")


#########################
# 3. Steane logical MSI
#########################

def steane_fidelity(circuit, label, shots=64):
    """Logical fidelity with T|label> of a noise-free circuit (ideal decoding), averaged over its branches."""
    state, _ = final_state(circuit, list(range(7)), shots=shots)
    return state_fidelity(MSI.logical_density_matrix(state), t_state(label))


def section_steane():
    print("\n=== 3. Steane MSI ===")
    # Decoded readout vs the tomography decoder, on all 128 bit strings, evaluated by Aer
    plan = plan_readout(MSI.STEANE, "Z")
    circuits, expected = [], []
    for value in range(128):
        bits = np.array([(value >> i) & 1 for i in range(7)], dtype=np.uint8)
        q, flag = QuantumRegister(7), QuantumRegister(1)
        m, out = ClassicalRegister(7, "m"), ClassicalRegister(1, "out")
        qc = QuantumCircuit(q, flag, m, out)
        for i in np.flatnonzero(bits):
            QuantumCircuit.x(qc, q[int(i)])
        QuantumCircuit.measure(qc, q, m)
        with QuantumCircuit.if_test(qc, MSI.decoded_logical_condition([m[i] for i in range(7)])):
            QuantumCircuit.x(qc, flag[0])
        QuantumCircuit.measure(qc, flag[0], out[0])
        circuits.append(qc)
        expected.append(decode_readout(bits, plan.checks, plan.support, "correct", plan.decoder,
                                       expected_syndrome=plan.check_signs < 0) ^ int(plan.sign < 0))
    sim = AerSimulator()
    result = sim.run(transpile(circuits, sim), shots=1).result()
    got = [int(next(iter(result.get_counts(i))).split()[0]) for i in range(128)]
    check(got == expected, "real-time decoded readout = tomography 'correct' decoder on all 128 bit strings")

    worst = {}
    for label in CARDINAL_STATES:
        for magic in (None, 0.0):
            for readout in MSI.MAGIC_READOUTS:
                key = f"{'injected' if magic is None else 'delivered'}, {readout}"
                F = steane_fidelity(MSI.steane_t_circuit(label, magic=magic, magic_readout=readout), label)
                worst[key] = min(worst.get(key, 1), F)
    check(min(worst.values()) > 1 - 1e-10, "logical T exact on every branch and cardinal input (injected / delivered "
          "magic state, decoded / raw readout)", f"min F = {min(worst.values()):.12f}")

    eps = 0.05
    F = steane_fidelity(MSI.steane_t_circuit("+", magic=eps), "+")
    check(abs(F - (1 - eps)) < 1e-10, "delivered mixed magic state with error eps gives F(T|+>) = 1 - eps", f"F = {F:.10f}")
    ft = MSI.distill(eps)
    F = steane_fidelity(MSI.steane_t_circuit("+", magic=ft), "+")
    check(abs(F - (1 - ft.output_error)) < 1e-10, "DistilledMagicState delivered with its output error", f"F = {F:.10f}")

    # Fault tolerance of the gadget: single Paulis on the magic block right before its readout
    harmful = {}
    for readout in MSI.MAGIC_READOUTS:
        base = MSI.steane_t_circuit("+", magic=0.0, magic_readout=readout)
        first_measure = next(i for i, inst in enumerate(base.data) if inst.operation.name == "measure")
        harmful[readout] = sum(steane_fidelity(with_fault(base, first_measure, {7 + q: p}), "+") < 1 - 1e-9
                               for q in range(7) for p in "XYZ")
    check(harmful["correct"] == 0 and harmful["raw"] > 0,
          "single faults before the magic readout: harmless when decoded, harmful with the raw parity",
          f"harmful: decoded {harmful['correct']}/21, raw {harmful['raw']}/21")

    # Non-FT injection: single Pauli faults after each of its instructions
    injection = QuantumCircuit(7)
    MSI.steane_inject_magic_state(injection, injection.qubits)
    bad = total = 0
    for i in range(1, len(injection.data) + 1):
        for q in range(7):
            for p in "XYZ":
                faulty = with_fault(injection.copy(), i, {q: p}) if i < len(injection.data) else injection.copy()
                if i == len(injection.data):
                    getattr(QuantumCircuit, p.lower())(faulty, q)
                total += 1
                bad += MSI.magic_state_error(MSI.logical_density_matrix(Statevector(faulty))) > 1e-9
    check(0 < bad < total, "some single faults in the non-FT injection cause a logical error", f"{bad} of {total}")


#########################
# 4. FT magic state
#########################

def section_ft_magic():
    print("\n=== 4. FT magic state ===")
    check(MSI.injected_magic_error() < 1e-12, "injected Steane magic state without noise is exactly |A_L>")
    injected = {p: MSI.injected_magic_error(make_noise(p)) for p in (1e-4, 1e-3)}
    distilled = {p: MSI.ft_magic_state(make_noise(p)).output_error for p in (1e-4, 1e-3)}
    ratio_in, ratio_out = injected[1e-3] / injected[1e-4], distilled[1e-3] / distilled[1e-4]
    check(8 < ratio_in < 12 and 700 < ratio_out < 1300, "injected error ~ p, distilled ~ p^3",
          f"p 1e-4 -> 1e-3: injected {injected[1e-4]:.2e} -> {injected[1e-3]:.2e}, "
          f"distilled {distilled[1e-4]:.2e} -> {distilled[1e-3]:.2e}")


#########################
# 5. Noisy end to end
#########################

def section_noisy():
    p = 1e-2
    print(f"\n=== 5. Noisy (uniform depolarizing, p = {p}), {SHOTS} shots per basis ===")
    noise = make_noise(p)
    tomo = LogicalStateTomography(MSI.STEANE, data_qubits=range(7))
    ft = MSI.ft_magic_state(noise)
    results = {}
    for name, qc in (("non-FT MSI", MSI.steane_t_circuit("+")), ("FT MSI", MSI.steane_t_circuit("+", magic=ft))):
        results[name] = tomo.run(qc, shots=SHOTS, noise_model=noise, seed=5).fidelity(t_state("+"))
        print(f"     Steane {name:11s} F(T|+>) = {results[name][0]:.4f} +- {results[name][1]:.4f}")
    difference = results["FT MSI"][0] - results["non-FT MSI"][0]
    error = np.hypot(results["FT MSI"][1], results["non-FT MSI"][1])
    check(difference > 3 * error, "distilled magic state gives a better logical T than non-FT injection",
          f"+{difference:.4f} +- {error:.4f}; magic error {ft.input_error:.3e} -> {ft.output_error:.3e}")

    physical = LogicalStateTomography(MSI.PHYSICAL_CODE, data_qubits=[0])
    for distilled in (False, True):
        r = physical.run(MSI.physical_t_circuit("+", distilled=distilled), shots=SHOTS, decode="raw",
                         noise_model=noise, seed=5)
        F, err = r.fidelity(t_state("+"))
        print(f"     physical {'distilled' if distilled else 'injected ':9s}  F(T|+>) = {F:.4f} +- {err:.4f}"
              f"   acceptance {np.mean(r.acceptance):.3f}   (reported, not checked)")


#########################
# 6. Device model
#########################

def section_device():
    print(f"\n=== 6. Device model (offline FakeNighthawk), {SHOTS} shots per basis ===")
    try:
        from qiskit_ibm_runtime.fake_provider import FakeNighthawk
    except ImportError:
        print("  [SKIP] qiskit_ibm_runtime is not installed")
        return
    device = AerSimulator.from_backend(FakeNighthawk())
    tomo = LogicalStateTomography(MSI.STEANE, data_qubits=range(7))

    error = MSI.injected_magic_error(NoiseModel(), backend=device, seed_transpiler=3)
    check(error < 1e-12, "injection transpiled to the device, simulated without noise, gives exactly |A_L>", f"{error:.1e}")

    ft = MSI.ft_magic_state(backend=device, seed_transpiler=3)
    delivered = MSI.steane_t_circuit("+", magic=ft)
    execute_ideal = MSI.ideal_delivery_executor(AerSimulator.from_backend(FakeNighthawk(), noise_model=None),
                                                seed_transpiler=3)
    F, err = tomo.run(MSI.steane_t_circuit("+", magic=0.0), shots=SHOTS, seed=1, executor=execute_ideal).fidelity(t_state("+"))
    check(F > 1 - 1e-9 or abs(F - 1) < 5 * err, "device layout and routing with a delivered state, no noise: logical T exact",
          f"F = {F:.4f} +- {err:.4f}")

    execute = MSI.ideal_delivery_executor(device, seed_transpiler=3)
    results = {}
    for name, qc in (("non-FT MSI", MSI.steane_t_circuit("+")), ("FT MSI", delivered)):
        results[name] = tomo.run(qc, shots=SHOTS, seed=2, executor=execute).fidelity(t_state("+"))
        print(f"     {name:11s} F(T|+>) = {results[name][0]:.4f} +- {results[name][1]:.4f}")
    difference = results["FT MSI"][0] - results["non-FT MSI"][0]
    error = np.hypot(results["FT MSI"][1], results["non-FT MSI"][1])
    check(difference > 3 * error, "device noise: distilled magic state gives a better logical T than non-FT injection",
          f"+{difference:.4f} +- {error:.4f}; magic error {ft.input_error:.3e} -> {ft.output_error:.3e}")


if __name__ == "__main__":
    start = time.time()
    section_physical()
    section_distillation()
    section_steane()
    section_ft_magic()
    section_noisy()
    section_device()
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'} in {time.time() - start:.0f}s")
    for failure in FAILURES:
        print("   FAILED:", failure)
    sys.exit(1 if FAILURES else 0)
