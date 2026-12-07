"""Validation of the unencoded magic-state-injection (MSI) T gadget.

Gadget (from Tests.ipynb):  |A> = T H |0>  on ancilla;  CNOT(data -> ancilla);
measure ancilla -> m;  if m == 1 apply S to data.   Expected net effect: T on data.

Three independent checks:
 1. Per-branch statevector check: project ancilla onto |m>, apply the correction,
    compare to T|psi> for Haar-random inputs (and the 6 Pauli eigenstates).
 2. Full dynamic-circuit run on AerSimulator (mid-circuit measurement + if_test),
    saving the data qubit's density matrix -> state fidelity vs T|psi>.
 3. Process fidelity: entangle data with a reference qubit (Choi state), run the
    gadget, compare the 2-qubit output to the Choi state of T.
Each check is repeated with the S correction removed as a negative control.
"""
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, AncillaRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, DensityMatrix, Operator, random_statevector, state_fidelity, partial_trace
from qiskit.circuit.library import TGate, SGate
from qiskit_aer import AerSimulator

T = Operator(TGate()).data
S = Operator(SGate()).data
PAULI_STATES = ["0", "1", "+", "-", "r", "l"]


def msi_gadget(correct=True, prep=None, ref=False):
    """Build the gadget. prep: optional 1-qubit Statevector to load on the data qubit.
    ref=True adds a reference qubit maximally entangled with data (for process fidelity)."""
    qreg, areg, creg = QuantumRegister(1, "q"), AncillaRegister(1, "a"), ClassicalRegister(1, "c")
    regs = [qreg, areg, creg]
    if ref:
        rreg = QuantumRegister(1, "r")
        regs.insert(0, rreg)
    qc = QuantumCircuit(*regs)
    if ref:
        qc.h(rreg[0]); qc.cx(rreg[0], qreg[0])
    elif prep is not None:
        qc.initialize(prep.data, qreg[0])
    qc.h(areg[0]); qc.t(areg[0])            # magic state |A> = T|+>
    qc.barrier()
    qc.cx(qreg[0], areg[0])
    qc.measure(areg[0], creg[0])
    if correct:
        with qc.if_test((creg[0], 1)):
            qc.s(qreg[0])
    return qc, qreg, areg


def branch_check(psi, correct=True):
    """Exact per-branch fidelity, independent of Aer's control flow."""
    A = np.array([1, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    state = np.kron(A, psi.data)          # qiskit little-endian: qubit0=data, qubit1=ancilla
    cx = np.array([[1,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0]])  # control q0, target q1
    state = cx @ state
    target = T @ psi.data
    out = {}
    for m in (0, 1):
        data = state.reshape(2, 2)[m]     # rows indexed by ancilla bit
        p = np.vdot(data, data).real
        data = data / np.sqrt(p)
        if m == 1 and correct:
            data = S @ data
        out[m] = (p, abs(np.vdot(target, data)) ** 2)
    return out


def aer_state_fidelity(psi, correct=True, shots=1):
    qc, qreg, _ = msi_gadget(correct, prep=psi)
    qc.save_density_matrix([qreg[0]])
    sim = AerSimulator(method="density_matrix")
    rho = sim.run(transpile(qc, sim), shots=shots).result().data()["density_matrix"]
    return state_fidelity(DensityMatrix(rho), Statevector(T @ psi.data))


def aer_process_fidelity(correct=True):
    qc, qreg, _ = msi_gadget(correct, ref=True)
    qc.save_density_matrix([qc.qubits[0], qreg[0]])   # [ref, data]
    sim = AerSimulator(method="density_matrix")
    rho = DensityMatrix(sim.run(transpile(qc, sim)).result().data()["density_matrix"])
    choi = Statevector([1, 0, 0, 1] / np.sqrt(2))       # |00>+|11>
    choi = choi.evolve(Operator(TGate()), qargs=[1])
    return state_fidelity(rho, choi)


if __name__ == "__main__":
    # Print every circuit under test so it can be inspected visually before trusting the numbers.
    for title, kwargs in [
        ("Gadget as tested in checks 1-2 (input |psi> = |+> shown as an example)", dict(correct=True, prep=Statevector.from_label("+"))),
        ("Negative control: same gadget with the S correction removed", dict(correct=False, prep=Statevector.from_label("+"))),
        ("Check 3 (process fidelity): data qubit entangled with reference qubit r", dict(correct=True, ref=True)),
    ]:
        print(f"\n--- {title} ---")
        print(msi_gadget(**kwargs)[0].draw(output="text", fold=120))

    rng = np.random.default_rng(1234)
    inputs = [(lbl, Statevector.from_label(lbl)) for lbl in PAULI_STATES]
    inputs += [(f"haar{i}", random_statevector(2, seed=int(rng.integers(1 << 31)))) for i in range(200)]

    for correct in (True, False):
        tag = "WITH S correction" if correct else "NO correction (negative control)"
        print(f"\n===== {tag} =====")
        f_br = {0: [], 1: []}; p_br = {0: [], 1: []}
        for lbl, psi in inputs:
            for m, (p, f) in branch_check(psi, correct).items():
                f_br[m].append(f); p_br[m].append(p)
        for m in (0, 1):
            print(f"  branch m={m}: P(m) mean={np.mean(p_br[m]):.4f}  "
                  f"fidelity min={np.min(f_br[m]):.10f} mean={np.mean(f_br[m]):.6f}")
        aer_f = [aer_state_fidelity(psi, correct) for _, psi in inputs[:6] + inputs[6:56]]
        print(f"  Aer dynamic circuit, branch-averaged state fidelity: min={min(aer_f):.10f} mean={np.mean(aer_f):.6f}")
        print(f"  Aer process (Choi) fidelity vs ideal T: {aer_process_fidelity(correct):.10f}")
