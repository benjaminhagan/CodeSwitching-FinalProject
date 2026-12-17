"""
Magic-state injection (MSI) of the T gate, with and without 15-to-1 magic-state distillation.

T = diag(1, e^{i pi/4}) is implemented with Clifford operations by consuming the magic state |A> = T|+>:

    data ──■───────────[S if m = 1]──  T|psi>
           │
    |A>  ──X── measure -> m

A Z error on |A> becomes a Z error on T|psi>, so the gate is exactly as good as its magic state.

Four circuits, all `label -> circuit` factories that plug into LogicalStateTomography / LogicalProcessTomography /
average_gate_fidelity (label is a cardinal state of LogicalTomography.CARDINAL_STATES; apply_t=False gives the
preparation alone, the identity baseline):

                    non-fault-tolerant                       fault-tolerant (15-to-1 distilled magic state)
    physical        physical_t_circuit(label)                physical_t_circuit(label, distilled=True)
    (qubit 0)         |A> = H, T on an ancilla                 |A> = output of a 15-to-1 factory in the same circuit
    Steane          steane_t_circuit(label)                  steane_t_circuit(label, magic=ft_magic_state(noise_model))
    (qubits 0-6)      |A_L> = H, T on the encoder's input      |A_L> = output of a 15-to-1 factory on Steane-encoded
                      qubit, then the encoder                  qubits, delivered noise-free (see "Modelling" below)

A fifth circuit, steane_t_circuit(label, magic="distill_then_inject"), injects a *physically* distilled magic state:
the 15-to-1 factory runs on bare qubits and its output is the encoder's input qubit (experiment "B"). The encoding
happens after the distillation, so the encoder's O(p) error is not distilled: see the docstring of
steane_distill_then_inject_magic_state.

Use PHYSICAL_CODE (data_qubits=[0]) or STEANE (data_qubits=range(7)) for the tomography.

The 15-to-1 factory (append_distillation) is the [[15,1,3]] Reed-Muller code (Library.reed_muller) in its compact
"rotation" form: 4 check qubits + 1 output qubit. Transversal T^dagger on the code is a product of 15 commuting
rotations exp(+i pi/8 Z^c), one per code qubit, with c = (X-check column of the qubit, 1); each is done by injecting one
magic state. The checks are measured in X at the end and the factory accepts only if all read +1 (register "ps_distill":
LogicalTomography discards shots in which a "ps_*" register holds a 1). A Z error on input q is the Pauli Z^c: it is
missed only if the columns of the faulty inputs sum to zero (a codeword of the [15,11,3] Hamming code, weight >= 3), and
flips the output when their number is odd, so the output error is 35 eps^3 + O(eps^4) (distill() computes it exactly).

Modelling
---------
- Physical circuits are simulated at the circuit level, the factory included (7 qubits).
- The Steane gadget (transversal CNOT, transversal Z readout decoded with the Hamming checks, transversal S
  correction) is simulated at the circuit level and is fault tolerant: any single fault in it is corrected.
- Non-FT Steane injection (H, T on one qubit, then the non-FT encoder) is simulated at the circuit level; a single
  fault can cause a logical error, so its error is O(p).
- The FT Steane magic state comes from a factory on 5 Steane blocks plus an injection block (>= 42 qubits), which
  cannot be simulated with the T gates in it. ft_magic_state() uses the standard (Bravyi-Kitaev) model instead:
    1. each input is a non-FT injected Steane block, simulated exactly under the noise model and read by ideal error
       correction, which gives the input error eps = 1 - <A|rho_L|A> (injected_magic_error);
    2. the inputs are twirled to (1 - eps)|A><A| + eps Z|A><A|Z (a free Clifford operation) and the factory's
       logical Clifford gates are ideal (transversal Steane Cliffords fail with probability O(p^2), the inputs with
       O(p)), so the output error is the exact closed form of distill();
    3. the output (1 - eps_out)|A_L><A_L| + eps_out Z_L|A_L><A_L|Z_L is written noise-free into the magic block with
       one `initialize` (plus a purifier qubit for the mixture); everything after it is circuit level and noisy.
  On a device model run such circuits with ideal_delivery_executor(backend): a plain transpile would synthesize the
  `initialize` into hundreds of noisy device gates.

Conventions: Qiskit's little-endian qubit order; the logical S of the Steane code is transversal S^dagger; a logical
outcome bit 1 means eigenvalue -1. Gates are added with QuantumCircuit's own methods (QuantumCircuit.h(qc, ..)) because
the circuit classes of this repository override h, s, t, ... with logical gates. msi_validation.py checks every piece.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from qiskit import AncillaRegister, ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.classical import expr
from qiskit.circuit.library import Initialize
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveDensityMatrix

import Library as Lib
from LogicalGeneral import LogicalCircuitGeneral
from LogicalTomography import CARDINAL_STATES, POSTSELECT_PREFIX, LogicalCode, plan_readout
from MWDecoder import generate_quantum_lookup_table

OMEGA = np.exp(1j * np.pi / 4)
MAGIC_STATE = Statevector(np.array([1, OMEGA]) / np.sqrt(2))   # |A> = T|+>
MAGIC_READOUTS = ("correct", "raw")


def _check_label(label):
    if label not in CARDINAL_STATES:
        raise ValueError(f"'{label}' is not a cardinal state label {CARDINAL_STATES}")


def magic_state_error(state) -> float:
    """1 - <A|rho|A> of a one-qubit (or decoded logical) state: the Z-error probability eps of its twirled form."""
    return 1 - float(state_fidelity(DensityMatrix(state), MAGIC_STATE, validate=False))


def twirled_magic_state(eps) -> DensityMatrix:
    """(1 - eps)|A><A| + eps Z|A><A|Z."""
    a = DensityMatrix(MAGIC_STATE).data
    z = np.diag([1, -1])
    return DensityMatrix((1 - eps) * a + eps * z @ a @ z)


####################################################
##### 1. 15-to-1 distillation: the [[15,1,3]] code #####
####################################################

# X stabilizers of the [[15,1,3]] Reed-Muller code (4 x 15). Their columns are the 15 distinct non-zero 4-bit vectors.
RM15_X_CHECKS = np.array([[c == "X" for c in row] for row in Lib.reed_muller["stabilizer_tableau"]
                          if set(row) <= {"I", "X"}], dtype=np.uint8)
_COLUMNS = {tuple(int(b) for b in column) for column in RM15_X_CHECKS.T}
if RM15_X_CHECKS.shape != (4, 15) or len(_COLUMNS) != 15 or (0, 0, 0, 0) in _COLUMNS:
    raise ValueError("Library.reed_muller: expected 4 X checks whose columns are the distinct non-zero 4-bit vectors")

# Weight enumerator of the Z-error patterns on the 15 inputs that pass all X checks (the [15,11,3] Hamming code):
# patterns of odd weight flip the output
_PATTERNS = (np.arange(2**15)[:, None] >> np.arange(15)) & 1
_UNDETECTED = ~((_PATTERNS @ RM15_X_CHECKS.T.astype(np.int64)) % 2).any(axis=1)
UNDETECTED_WEIGHTS = np.bincount(_PATTERNS[_UNDETECTED].sum(axis=1), minlength=16)   # [1, 0, 0, 35, 105, ...]
del _PATTERNS, _UNDETECTED


def distillation_round(eps) -> tuple[float, float]:
    """
    (acceptance, output error) of one 15-to-1 round, exact for inputs (1 - eps)|A><A| + eps Z|A><A|Z and ideal Cliffords.

    acceptance = 1 - 15 eps + O(eps^2), output error = 35 eps^3 + O(eps^4).
    """
    w = np.arange(16)
    probability = UNDETECTED_WEIGHTS * eps**w * (1 - eps) ** (15 - w)
    acceptance = float(probability.sum())
    return acceptance, float(probability[w % 2 == 1].sum() / acceptance)


@dataclass(frozen=True)
class DistilledMagicState:
    """A magic state (1 - output_error)|A><A| + output_error Z|A><A|Z made by `rounds` rounds of 15-to-1 distillation."""
    input_error: float
    output_error: float
    acceptance: tuple           # probability that the factory accepts, per round

    @property
    def rounds(self) -> int:
        return len(self.acceptance)

    @property
    def inputs_per_output(self) -> float:
        """Expected number of input magic states consumed per accepted output: prod(15 / acceptance)."""
        return float(np.prod([15 / a for a in self.acceptance]))

    @property
    def state(self) -> DensityMatrix:
        return twirled_magic_state(self.output_error)


def distill(input_error, rounds=1) -> DistilledMagicState:
    """`rounds` rounds of 15-to-1 distillation (ideal Cliffords) of twirled inputs with Z-error probability input_error."""
    eps, acceptance = float(input_error), []
    for _ in range(rounds):
        accepted, eps = distillation_round(eps)
        acceptance.append(accepted)
    return DistilledMagicState(float(input_error), eps, tuple(acceptance))


################################
##### 2. Physical injection #####
################################

# The trivial [[1,1,1]] code: lets LogicalStateTomography read out an unencoded qubit (no checks, decode = raw).
PHYSICAL_CODE = LogicalCode("physical", n=1, d=1, stabilizers=[],
                            logicals={"X": Pauli("X"), "Y": Pauli("Y"), "Z": Pauli("Z")})


def prepare_cardinal(qc, qubit, label):
    """One-qubit cardinal state `label` from |0>: X for 1 and -, then H for the equator, then S (r = |+i>) or S^dagger (l)."""
    _check_label(label)
    if label in "1-":
        QuantumCircuit.x(qc, qubit)
    if label in "+-rl":
        QuantumCircuit.h(qc, qubit)
    if label == "r":
        QuantumCircuit.s(qc, qubit)
    if label == "l":
        QuantumCircuit.sdg(qc, qubit)


def prepare_magic_state(qc, qubit):
    """|A> = T|+> on a fresh `qubit` by H, T (non-fault-tolerant: noisy like any gate)."""
    QuantumCircuit.h(qc, qubit)
    QuantumCircuit.t(qc, qubit)


def inject_t(qc, target, magic, clbit, dagger=False):
    """
    T (dagger=False) or T^dagger (dagger=True) on `target` by consuming the magic state |A> held by `magic`.

    CNOT target -> magic and measure magic into `clbit` (= m). This leaves T|psi> on the target for m = 0 and
    T^dagger|psi> for m = 1 (up to a global phase), so T is completed by S when m = 1 and T^dagger by S^dagger when m = 0.
    """
    QuantumCircuit.cx(qc, target, magic)
    QuantumCircuit.measure(qc, magic, clbit)
    with QuantumCircuit.if_test(qc, (clbit, 0 if dagger else 1)):
        if dagger:
            QuantumCircuit.sdg(qc, target)
        else:
            QuantumCircuit.s(qc, target)


def _gray_code_columns(r=4):
    """The 2^r - 1 non-zero r-bit vectors in Gray-code order: consecutive vectors differ in one bit."""
    return [np.array([(g >> i) & 1 for i in range(r)], dtype=np.uint8) for g in (k ^ (k >> 1) for k in range(1, 2**r))]


def append_distillation(qc, output, name="distill"):
    """
    Append a 15-to-1 factory to `qc`; the fresh qubit `output` receives the distilled |A> = T|+>.

    Adds registers <name>_checks (4), <name>_inj (1), c_<name>_inj (1) and ps_<name> (4); the "ps_" prefix makes
    LogicalTomography discard every shot in which the factory rejects.
      1. checks and output in |+>
      2. for each X-check column c of the [[15,1,3]] code, in Gray-code order: CNOT the check that changed since the
         previous column onto the output, then T^dagger on the output by injecting a magic state made by H, T on the
         injection qubit. Inside the CNOT frame this is exp(+i pi/8 Z^(c, 1)), the image of T^dagger on one code qubit.
      3. undo the CNOT frame, measure the checks in X into ps_<name>
    """
    checks = QuantumRegister(4, f"{name}_checks")
    ancilla = QuantumRegister(1, f"{name}_inj")
    inject_bit = ClassicalRegister(1, f"c_{name}_inj")
    postselect = ClassicalRegister(4, f"{POSTSELECT_PREFIX}{name}")
    for register in (checks, ancilla, inject_bit, postselect):
        qc.add_register(register)

    QuantumCircuit.h(qc, checks)
    QuantumCircuit.h(qc, output)
    QuantumCircuit.barrier(qc)

    frame = np.zeros(4, dtype=np.uint8)   # the X-check part of the parity currently held by the output qubit
    for column in _gray_code_columns():
        for i in np.flatnonzero(column != frame):
            QuantumCircuit.cx(qc, checks[int(i)], output)
        frame = column
        QuantumCircuit.reset(qc, ancilla[0])
        prepare_magic_state(qc, ancilla[0])
        inject_t(qc, output, ancilla[0], inject_bit[0], dagger=True)
        QuantumCircuit.barrier(qc)

    for i in np.flatnonzero(frame):
        QuantumCircuit.cx(qc, checks[int(i)], output)
    QuantumCircuit.h(qc, checks)
    QuantumCircuit.measure(qc, checks, postselect)


def physical_t_circuit(label="0", apply_t=True, distilled=False):
    """
    Unencoded T by magic-state injection on data qubit 0, starting from the cardinal state `label`.

    distilled=False: non-FT, the magic state is prepared by H, T on the ancilla (2 qubits; with label "0" this is the
                     gadget of Tests.ipynb, registers q, a, c).
    distilled=True:  the magic state is the output of a 15-to-1 factory built into the same circuit (7 qubits); shots
                     the factory rejects are discarded by the tomography (register "ps_distill").
    """
    q, a, c = QuantumRegister(1, "q"), AncillaRegister(1, "a"), ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, a, c)
    prepare_cardinal(qc, q[0], label)
    if not apply_t:
        return qc
    if distilled:
        append_distillation(qc, a[0])
    else:
        prepare_magic_state(qc, a[0])
    QuantumCircuit.barrier(qc)
    inject_t(qc, q[0], a[0], c[0])
    return qc


#################################
##### 3. Logical MSI: Steane #####
#################################

# LogicalCircuitGeneral stores the encoder in standard-form order: position j is code qubit STEANE_QUBIT_MAP[j].
_STEANE_GENERATOR = LogicalCircuitGeneral(1, **Lib.steane)
STEANE = LogicalCode.from_generator(_STEANE_GENERATOR, name="steane")
STEANE_ENCODER = _STEANE_GENERATOR.encoding_circuit
STEANE_QUBIT_MAP = [int(q) for q in _STEANE_GENERATOR.qubit_map]
STEANE_INPUT = STEANE_QUBIT_MAP[-1]                      # code qubit that carries the encoder's input state
STEANE_X_SUPPORT = [q for q, bit in enumerate(STEANE.logicals["X"].x) if bit]
STEANE_Z_CHECKS = plan_readout(STEANE, "Z").checks      # Hamming parity checks of a transversal Z readout


def _append_steane_encoder(qc, block):
    QuantumCircuit.compose(qc, STEANE_ENCODER, [block[q] for q in STEANE_QUBIT_MAP], inplace=True)


def steane_prepare_cardinal(qc, block, label):
    """Logical cardinal state `label` on a 7-qubit Steane block: the encoder, then transversal X_L / H / S^dagger / S."""
    _check_label(label)
    _append_steane_encoder(qc, block)
    if label in "1-":
        QuantumCircuit.x(qc, [block[q] for q in STEANE_X_SUPPORT])
    if label in "+-rl":
        QuantumCircuit.h(qc, block)
    if label == "r":
        QuantumCircuit.sdg(qc, block)   # transversal S^dagger = logical S
    if label == "l":
        QuantumCircuit.s(qc, block)


def steane_inject_magic_state(qc, block):
    """
    Non-fault-tolerant |A_L> on a fresh Steane block: H, T on the encoder's input qubit, then the encoder.

    A single fault on the input qubit or in the encoder can cause a logical error: the logical error rate is O(p).
    """
    QuantumCircuit.h(qc, block[STEANE_INPUT])
    QuantumCircuit.t(qc, block[STEANE_INPUT])
    _append_steane_encoder(qc, block)


def steane_distill_then_inject_magic_state(qc, block, name="distill"):
    """
    |A_L> on a fresh Steane block from a physically distilled magic state ("distill, then inject"):
    a 15-to-1 factory (append_distillation, registers <name>_*, ps_<name>) writes |A> onto the encoder's input qubit,
    then the non-FT encoder runs. Shots the factory rejects are discarded by the tomography (register ps_<name>).

    Distillation removes errors of the 15 input magic states only. The encoder comes afterwards and its O(p) faults
    reach the logical state undistilled; the encoder, not the H, T magic state, dominates the error of
    steane_inject_magic_state, so this cannot beat it by more than the input's (small) share. Inject-then-distill
    (ft_magic_state) is the order that removes the encoder's error.
    """
    append_distillation(qc, block[STEANE_INPUT], name=name)
    QuantumCircuit.barrier(qc)
    _append_steane_encoder(qc, block)


def _encoded(prepare) -> np.ndarray:
    """7-qubit state vector of the noise-free encoder applied to the one-qubit state made by `prepare` (gate names)."""
    qc = QuantumCircuit(7)
    for gate in prepare:
        getattr(QuantumCircuit, gate)(qc, STEANE_INPUT)
    _append_steane_encoder(qc, qc.qubits)
    return Statevector(qc).data


_A_L = _encoded(["h", "t"])           # |A_L>
_ZA_L = _encoded(["x", "h", "t"])     # T|-> = Z|A> encoded: Z_L|A_L>


def steane_deliver_magic_state(qc, block, error=0.0, purifier=None):
    """
    Noise-free delivery of (1 - error)|A_L><A_L| + error Z_L|A_L><A_L|Z_L onto a Steane block (one `initialize`).

    It stands in for a logical magic state handed over by a factory that is simulated elsewhere (ft_magic_state).
    Noise models attach errors to gate names, so `initialize` itself is noise free. A mixed state (error > 0) is
    written as a purification on the extra qubit `purifier`, which nothing else may touch.
    """
    if error == 0:
        QuantumCircuit.initialize(qc, _A_L, list(block))
        return
    if purifier is None:
        raise ValueError("A delivered magic state with error > 0 needs a purifier qubit")
    vector = np.concatenate([np.sqrt(1 - error) * _A_L, np.sqrt(error) * _ZA_L])   # purifier is the highest bit
    QuantumCircuit.initialize(qc, vector, list(block) + [purifier])


def _parity(bits):
    """Classical expression: XOR of `bits` (a Bool)."""
    out = expr.lift(bits[0])
    for bit in bits[1:]:
        out = expr.bit_xor(out, bit)
    return out


def decoded_logical_condition(bits):
    """
    Real-time decoded logical Z outcome of a transversal Z readout of a Steane block (True for outcome 1 / eigenvalue -1).

    The bare outcome is the parity of all seven bits (Z^7 is a representative of Z_L). The minimum-weight correction of
    a non-zero Hamming syndrome is one bit flip, which always flips that parity, so the decoded outcome is
    parity XOR (syndrome != 0): one wrong bit is always corrected. Same rule as decode="correct" of the tomography.
    """
    bits = list(bits)
    syndrome = [_parity([bits[j] for j in np.flatnonzero(row)]) for row in STEANE_Z_CHECKS]
    flip = syndrome[0]
    for check in syndrome[1:]:
        flip = expr.logic_or(flip, check)
    return expr.bit_xor(_parity(bits), flip)


def steane_t_gadget(qc, data, magic, creg, magic_readout="correct"):
    """
    Logical T on the Steane block `data`, consuming the logical magic state on the Steane block `magic`.

    Transversal CNOT data -> magic, transversal Z readout of the magic block into `creg`, then logical S (transversal
    S^dagger) when the logical outcome is 1.
    magic_readout: "correct" - outcome decoded with the Hamming checks (one faulty bit tolerated): fault tolerant
                   "raw"     - bare parity of the seven bits (the circuit of the original Tomography_Demo.ipynb)
    """
    if magic_readout not in MAGIC_READOUTS:
        raise ValueError(f"magic_readout must be one of {MAGIC_READOUTS}")
    QuantumCircuit.cx(qc, data, magic)
    QuantumCircuit.measure(qc, magic, creg)
    bits = [creg[i] for i in range(len(creg))]
    condition = _parity(bits) if magic_readout == "raw" else decoded_logical_condition(bits)
    with QuantumCircuit.if_test(qc, condition):
        QuantumCircuit.sdg(qc, data)


def steane_t_circuit(label="0", apply_t=True, magic=None, magic_readout="correct"):
    """
    Logical T by magic-state injection on a Steane data block (circuit qubits 0-6), from the cardinal state `label`.

    Registers: data (7), magic (7), m (7 bits of the magic readout), and "purifier" (1) for a mixed delivered state.
    magic: None                  - non-FT: the magic block is made by steane_inject_magic_state, in this circuit
           "distill_then_inject" - the magic block is made by steane_distill_then_inject_magic_state, in this circuit
                                   (physical 15-to-1, then the non-FT encoder; runs on hardware)
           DistilledMagicState   - FT: its output (e.g. ft_magic_state(noise_model)) is delivered noise-free
           a number eps          - the twirled magic state with logical Z-error probability eps is delivered noise-free
    magic_readout: "correct" (decoded, fault tolerant) or "raw" (bare parity; magic=None and magic_readout="raw" is the
           MSI circuit of the original Tomography_Demo.ipynb, gate for gate)
    apply_t=False returns the preparation alone (identity baseline), with the data, magic and m registers.
    """
    data, magic_block = QuantumRegister(7, "data"), QuantumRegister(7, "magic")
    m = ClassicalRegister(7, "m")
    qc = QuantumCircuit(data, magic_block, m)
    steane_prepare_cardinal(qc, data, label)
    if not apply_t:
        return qc

    if magic is None:
        QuantumCircuit.barrier(qc)
        steane_inject_magic_state(qc, magic_block)
    elif isinstance(magic, str):
        if magic != "distill_then_inject":
            raise ValueError(f"Unknown magic state source '{magic}'")
        QuantumCircuit.barrier(qc)
        steane_distill_then_inject_magic_state(qc, magic_block)
    else:
        error = magic.output_error if isinstance(magic, DistilledMagicState) else float(magic)
        purifier = None
        if error > 0:
            purifier = QuantumRegister(1, "purifier")
            qc.add_register(purifier)
            purifier = purifier[0]
        QuantumCircuit.barrier(qc)
        steane_deliver_magic_state(qc, magic_block, error, purifier)
    QuantumCircuit.barrier(qc)
    steane_t_gadget(qc, data, magic_block, m, magic_readout)
    return qc


#############################################
##### 4. Characterizing the FT magic state #####
#############################################

_DECODED_OBSERVABLES = {}


def _decoded_observables(code):
    """{P: matrix O_P} with Tr(rho O_P) = <P_L> after ideal minimum-weight error correction of rho."""
    key = (code.name, code.n, tuple(str(s) for s in code.stabilizers))
    if key in _DECODED_OBSERVABLES:
        return _DECODED_OBSERVABLES[key]
    n, r = code.n, len(code.stabilizers)
    if n > 10:
        raise ValueError("logical_density_matrix builds 2^n x 2^n matrices and is limited to n <= 10")

    G = np.zeros((2, r, n), dtype=np.uint8)
    for i, stabilizer in enumerate(code.stabilizers):
        G[0, i], G[1, i] = stabilizer.x, stabilizer.z
    lookup = generate_quantum_lookup_table(G)  # syndrome -> minimum-weight Pauli error (x bits, z bits)

    # Projectors onto every joint eigenspace of the stabilizers; bit i = 1 means stabilizer i reads -1
    identity = np.eye(2**n, dtype=complex)
    projectors = {(): identity}
    for stabilizer in code.stabilizers:
        matrix = stabilizer.to_matrix()
        projectors = {k + (bit,): P @ (identity + (-1) ** bit * matrix) / 2
                      for k, P in projectors.items() for bit in (0, 1)}

    observables = {}
    for p in "XYZ":
        logical = code.logicals[p]
        # The correction of syndrome s maps P_L to -P_L when it anticommutes with P_L
        signs = sum((1 if Pauli((error[1], error[0])).commutes(logical) else -1) * projectors[tuple(int(b) for b in s)]
                    for s, error in lookup.items())
        observables[p] = logical.to_matrix() @ signs
    _DECODED_OBSERVABLES[key] = observables
    return observables


def logical_density_matrix(state, code=STEANE) -> DensityMatrix:
    """
    Logical one-qubit state of a noisy code block after *ideal* error correction: every stabilizer is measured
    perfectly, the minimum-weight correction (MWDecoder) is applied and the logical Bloch vector is read off.
    `state` is the n-qubit state of the block (qubit i = code qubit i); n <= 10.
    """
    rho = DensityMatrix(state).data
    observables = _decoded_observables(code)
    bloch = [float(np.real(np.trace(rho @ observables[p]))) for p in "XYZ"]
    sigma = [Pauli(p).to_matrix() for p in "XYZ"]
    return DensityMatrix((np.eye(2) + sum(r * s for r, s in zip(bloch, sigma))) / 2)


def injected_logical_state(noise_model=None, backend=None, seed_transpiler=None) -> DensityMatrix:
    """
    Logical state of a non-FT injected Steane block (steane_inject_magic_state) under noise, after ideal error
    correction. Exact (Aer density-matrix simulation, no shots).

    noise_model: an Aer NoiseModel (None: noise free, or the backend's own model).
    backend: a device model, e.g. AerSimulator.from_backend(ibm_backend). The injection is transpiled to it, as every
        circuit run on it is, and simulated with the errors of the device qubits it lands on.
    Without a backend the circuit is transpiled to Aer as LogicalStateTomography.measure does, so the injection gets
    the same errors here as inside steane_t_circuit.
    """
    qc = QuantumCircuit(7)
    steane_inject_magic_state(qc, qc.qubits)
    run_options = {"method": "density_matrix", "shots": 1}
    if backend is None:
        backend = AerSimulator(noise_model=noise_model) if noise_model is not None else AerSimulator()
    elif noise_model is not None:
        run_options["noise_model"] = noise_model
    transpiled = transpile(qc, backend, seed_transpiler=seed_transpiler)
    block = transpiled.layout.final_index_layout() if transpiled.layout is not None else list(range(7))
    transpiled.append(SaveDensityMatrix(7, label="block"), [transpiled.qubits[q] for q in block])
    state = backend.run(transpiled, **run_options).result().data(0)["block"]
    return logical_density_matrix(state, STEANE)


def injected_magic_error(noise_model=None, backend=None, seed_transpiler=None) -> float:
    """Error eps = 1 - <A|rho_L|A> of a non-FT injected Steane magic state (see injected_logical_state)."""
    return magic_state_error(injected_logical_state(noise_model, backend, seed_transpiler))


def ft_magic_state(noise_model=None, rounds=1, backend=None, seed_transpiler=None) -> DistilledMagicState:
    """
    The fault-tolerant Steane magic state: `rounds` rounds of 15-to-1 distillation of non-FT injected Steane magic
    states, in the model of the module docstring (exact inputs, twirled; ideal logical Cliffords in the factory).

    Pass it as `magic` to steane_t_circuit; on a device model run that circuit with ideal_delivery_executor(backend).
    Report its `inputs_per_output` (injected blocks per T gate) next to the fidelity.
    """
    return distill(injected_magic_error(noise_model, backend, seed_transpiler), rounds)


def ideal_delivery_executor(backend, **transpile_options):
    """
    An `executor` for LogicalStateTomography.measure (and LogicalProcessTomography / average_gate_fidelity) that runs
    circuits on a device-model backend, e.g. AerSimulator.from_backend(ibm_backend), keeping delivered states exact.

    Same as backend=, except that it transpiles against a copy of backend.target that also accepts `initialize`: every
    other operation is mapped, routed and made noisy as usual, while the delivery stays one noise-free instruction.
    Use the same executor for every protocol of a comparison (for circuits without delivery it equals backend=).
    """
    target = copy.deepcopy(backend.target)
    if "initialize" not in target.operation_names:
        target.add_instruction(Initialize, name="initialize")

    def run(circuits, shots=4096, seed=None):
        transpiled = transpile(list(circuits), target=target, **transpile_options)
        options = {} if seed is None else {"seed_simulator": seed}
        result = backend.run(transpiled, shots=shots, **options).result()
        return [result.get_counts(i) for i in range(len(transpiled))]
    return run
