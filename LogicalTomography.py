"""
Logical quantum state tomography and process tomography for a single encoded qubit.

State tomography of one logical qubit means estimating its logical Bloch vector
(<X_L>, <Y_L>, <Z_L>). Each component is measured in a separate experiment, and every
experiment re-runs the full state-preparation circuit with a different readout appended.

Process tomography of a logical gate means estimating the map it applies to that Bloch vector,
r_out = R r_in + t. It is state tomography of the gate's output, repeated for the six logical
cardinal input states.

Pipeline
--------
1. LogicalCode              - the stabilizers and logical X/Y/Z of a code, written as signed Paulis in
                              *physical* qubit order (code qubit i = i-th data qubit of the circuit).
2. ReadoutPlan              - for one logical Pauli: which single-qubit basis to measure each data
                              qubit in, how to turn those bits into the logical outcome, and which
                              stabilizers can be checked from the same bits (used to detect/correct errors).
3. LogicalStateTomography   - appends the readout to a copy of any state-preparation circuit, runs it,
                              and turns the counts into a Bloch vector with decode = "raw" | "detect" | "correct".
4. TomographyResult         - the logical Bloch vector with standard errors, density matrix and fidelity.
5. LogicalProcessTomography - runs the state tomography on the output of a gate for each of the six
                              cardinal inputs and combines the six Bloch vectors into a process.
6. ProcessTomographyResult  - the Pauli transfer matrix with standard errors, Choi/chi matrices,
                              process fidelity and average gate fidelity.

The tomography does not care how the logical state or gate was made (code switching, magic-state
injection, ...). It only needs the circuit and which circuit qubits hold the code block.

Post-selection
--------------
A circuit may flag shots for rejection: every classical register whose name starts with
POSTSELECT_PREFIX ("ps_") must read all zeros, otherwise the shot is discarded in every decode mode and
counted in the acceptance (e.g. a failed magic-state distillation in MagicStateInjection.py).
Rules that are not "all zeros" (e.g. the flag and consistency checks of CodeSwitchingFT.py) are given as
LogicalStateTomography(..., postselect=rule): rule(registers, circuit) -> bool, where registers maps every
classical register name to its bit string (Qiskit order: bit 0 last) and circuit is the measurement circuit
the shot came from. A shot is kept only if it passes both.

Conventions
-----------
- Qiskit Pauli labels are printed with qubit 0 on the *right*; everything else in this file
  (bases, supports, checks, measured bits) is indexed with qubit 0 *first*.
- A logical outcome bit of 0 means eigenvalue +1 and 1 means eigenvalue -1.
- Pauli transfer matrices are 4x4, real, and ordered (I, X, Y, Z) in both rows and columns.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from qiskit import AncillaRegister, ClassicalRegister, QuantumCircuit, transpile
from qiskit.quantum_info import (PTM, Chi, Choi, DensityMatrix, Operator, Pauli, PauliList, Statevector,
                                 process_fidelity, state_fidelity)
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel

import Library as Lib
from LogicalGeneral import LogicalCircuitGeneral as CodeGenerator
from MWDecoder import decode_readout, generate_readout_lookup_table

LOGICAL_PAULIS = ("X", "Y", "Z")
CARDINAL_STATES = ("0", "1", "+", "-", "r", "l")  # Qiskit labels: r = |+i>, l = |-i>
DECODE_MODES = ("raw", "detect", "correct")

# The (+1, -1) eigenstates of each logical Pauli, as CARDINAL_STATES labels. Process tomography
# gets column P of the Pauli transfer matrix from the difference of the outputs of such a pair.
CARDINAL_PAIRS = {"X": ("+", "-"), "Y": ("r", "l"), "Z": ("0", "1")}
READOUT_METHODS = ("transversal", "ancilla")

# Classical registers named POSTSELECT_PREFIX + ... must read all zeros for a shot to be kept. Rejected shots
# are collected under the counts key REJECTED, so that reconstruct() discards them and reports them in the acceptance.
POSTSELECT_PREFIX = "ps_"
REJECTED = "rejected"

# Each single-qubit Pauli is stored as an integer code = x + 2*z, so that
#   0 -> I,  1 -> X,  2 -> Z,  3 -> Y
# and _PAULI_CHARS[code] gives back the letter.
_PAULI_CHARS = "IXZY"

# Single-qubit Pauli matrices, used to go between Bloch vectors and density matrices
_SIGMA = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _pauli_codes(pauli):
    """
    Integer code (0 I, 1 X, 2 Z, 3 Y) of every qubit, indexed by qubit.

    Works on a Pauli (returns shape (n,)) and on a PauliList (returns shape (len, n)).
    """
    return pauli.x.astype(np.int8) + 2 * pauli.z.astype(np.int8)


def _pauli_string(pauli):
    """Pauli letters with qubit 0 first (the reverse of Qiskit's printed label), without sign."""
    return "".join(_PAULI_CHARS[code] for code in _pauli_codes(pauli))


def _sign(pauli: Pauli) -> int:
    """+1 or -1 prefactor of a Hermitian Pauli."""
    if pauli.phase not in (0, 2):
        raise ValueError(f"Pauli {pauli} is not Hermitian")
    return 1 if pauli.phase == 0 else -1


def _bloch_to_density_matrix(bloch) -> DensityMatrix:
    """rho = (I + r_x X + r_y Y + r_z Z) / 2."""
    return DensityMatrix((np.eye(2) + sum(r * _SIGMA[p] for r, p in zip(bloch, LOGICAL_PAULIS))) / 2)


############################
##### Code description #####
############################

@dataclass
class LogicalCode:
    """
    A [[n,1,d]] stabilizer code in physical qubit order (code qubit i = i-th data qubit).

    Use LogicalCode.from_name("steane") / LogicalCode.from_name("ten_one_two") for the codes in
    Library.py, or LogicalCode.from_generator for any LogicalCircuitGeneral instance.
    """

    name: str
    n: int
    d: int
    stabilizers: list[Pauli]
    logicals: dict[str, Pauli]  # keys "X", "Y", "Z", with Y_L = i X_L Z_L

    def __post_init__(self):
        # Sanity checks: logicals are Hermitian, commute with every stabilizer and anticommute pairwise
        for label, logical in self.logicals.items():
            _sign(logical)
            if not all(logical.commutes(stabilizer) for stabilizer in self.stabilizers):
                raise ValueError(f"Logical {label} does not commute with the stabilizers of {self.name}")

        X, Y, Z = (self.logicals[p] for p in LOGICAL_PAULIS)
        if X.commutes(Z) or X.commutes(Y) or Y.commutes(Z):
            raise ValueError(f"Logical Paulis of {self.name} do not mutually anticommute")

    @classmethod
    def from_generator(cls, generator, name="code"):
        """
        Build from a LogicalCircuitGeneral instance, mapping everything back to physical qubit order.

        LogicalCircuitGeneral brings the stabilizer tableau to standard form by permuting columns, and
        stores its tableau, logical operators and encoder in that permuted order: standard-form
        position j is physical qubit generator.qubit_map[j]. This is the same mapping CodeSwitching.py
        uses when it appends the encoder with self.append(encoding_gate, qubit_map).
        """
        if generator.k != 1:
            raise NotImplementedError("Only k = 1 codes are supported")
        n = generator.n
        qubit_map = [int(q) for q in generator.qubit_map]

        # Stabilizers: rows of the tableau are strings in standard-form order
        stabilizers = []
        for row in generator.stabilizer_tableau:
            chars = ["I"] * n
            for j, pauli_char in enumerate(row):
                chars[qubit_map[j]] = pauli_char
            stabilizers.append(Pauli("".join(chars)[::-1]))  # Qiskit labels put qubit 0 last

        # Logical operators: place the standard-form logical circuits onto the physical qubits
        def to_physical_pauli(circuit):
            qc = QuantumCircuit(n)
            qc.compose(circuit, qubits=qubit_map, inplace=True)
            return Pauli(qc)

        X = to_physical_pauli(generator.LogicalXCircuit)
        Z = to_physical_pauli(generator.LogicalZCircuit)
        Y = 1j * X.dot(Z)  # Y = iXZ, so that it is Hermitian with the right sign

        return cls(name, n, generator.d, stabilizers, {"X": X, "Y": Y, "Z": Z})

    @classmethod
    def from_name(cls, code_name):
        """Build one of the codes in Library.py by name: "steane", or "ten_one_two" (alias "tot")."""
        if code_name == "tot" or code_name == "ten_one_two":
            return cls.from_generator(CodeGenerator(1, **Lib.ten_one_two), name="ten_one_two")
        elif code_name == "steane":
            return cls.from_generator(CodeGenerator(1, **Lib.steane), name="steane")
        else:
            raise ValueError("Not a valid code name")

    @classmethod
    def steane(cls):
        return cls.from_name("steane")

    @classmethod
    def ten_one_two(cls):
        return cls.from_name("ten_one_two")

    def stabilizer_group(self) -> PauliList:
        """All 2^(n-k) elements of the stabilizer group, with signs."""
        group = PauliList(["I" * self.n])
        for generator in self.stabilizers:
            # The group generated so far, plus the same elements multiplied by the new generator
            group = group + group.dot(generator)
        return group


############################
##### Readout planning #####
############################

@dataclass
class ReadoutPlan:
    """
    How to read one logical Pauli out of a single-qubit product measurement.

    Every data qubit is measured in the X, Y or Z basis given by `basis`. The logical outcome is
    the parity of the measured bits on `support`, and each row of `checks` is a stabilizer whose
    value can be computed from the same bits (its parity should match its sign if no error occurred).
    """

    logical: str                # "X", "Y" or "Z"
    basis: str                  # basis[i] in "XYZ": measurement basis of code qubit i
    operator: Pauli             # representative of the logical operator that is readable in `basis`
    support: np.ndarray         # (n,) 0/1: measured bits whose parity gives the logical outcome
    sign: int                   # logical eigenvalue = sign * (-1)^(parity over support)
    checks: np.ndarray          # (c, n) 0/1: one row per parity check (stabilizer readable in `basis`)
    check_signs: np.ndarray     # (c,) +-1: a check is violated when check_sign * (-1)^parity = -1
    decoder: dict = field(repr=False, default_factory=dict)  # syndrome tuple -> bits to flip (None = ambiguous)

    def describe(self):
        sign_char = "-" if self.sign < 0 else "+"
        return (f"{self.logical}_L: basis {self.basis}, operator {sign_char}{_pauli_string(self.operator)} "
                f"(qubit 0 first), {len(self.checks)} parity checks")


def _readable_in_basis(pauli_codes, basis):
    """
    Which Paulis can be read from a product measurement in `basis`.

    A Pauli is readable when, on every qubit, it is either I or the Pauli that qubit is measured in.
    pauli_codes has shape (m, n) and basis has shape (n,); returns a boolean array of shape (m,).
    """
    return ((pauli_codes == 0) | (pauli_codes == basis)).all(axis=1)


def _gf2_independent_rows(rows):
    """
    Indices of a maximal linearly independent (over GF(2)) subset of rows, chosen greedily in order.

    Each row is read as a binary number; `pivots` keeps one reduced row per leading bit, which is
    ordinary Gaussian elimination. A row that reduces to zero depends on earlier rows and is skipped.
    """
    pivots = {}
    chosen = []
    for index, row in enumerate(rows):
        value = int("".join(map(str, row)), 2)
        while value:
            leading_bit = value.bit_length()
            if leading_bit not in pivots:
                pivots[leading_bit] = value
                chosen.append(index)
                break
            value ^= pivots[leading_bit]
    return chosen


def plan_readout(code: LogicalCode, logical: str, group: PauliList | None = None) -> ReadoutPlan:
    """
    Choose the product measurement basis for one logical Pauli that exposes the most stabilizer checks.

    Every representative L*S (S in the stabilizer group) of the logical operator L fixes the basis on
    its own support. The remaining qubits are all filled with the same basis, X, Y or Z. Candidates
    are ranked by, in order:
        1. most stabilizers readable in the basis (more parity checks),
        2. fewest distinct single-qubit bases (simpler readout),
        3. lowest-weight logical representative.
    """
    if group is None:
        group = code.stabilizer_group()
    group_codes = _pauli_codes(group)

    # All representatives of the logical operator: L times every stabilizer group element
    representatives = group.dot(code.logicals[logical])
    representative_codes = _pauli_codes(representatives)

    # Step 1: search over (representative, fill) pairs for the best-ranked basis
    n_checks_by_basis = {}  # cache: the same basis can come from several representatives
    best_key, best_index, best_basis = None, None, None
    for index, rep_code in enumerate(representative_codes):
        weight = int(np.count_nonzero(rep_code))
        # A full-weight representative leaves no qubits to fill, so a single candidate suffices
        fills = (1, 2, 3) if weight < code.n else (0,)
        for fill in fills:
            basis = np.where(rep_code > 0, rep_code, fill)
            basis_key = basis.tobytes()
            if basis_key not in n_checks_by_basis:
                n_checks_by_basis[basis_key] = int(_readable_in_basis(group_codes, basis).sum())

            key = (-n_checks_by_basis[basis_key], len(set(basis.tolist())), weight)
            if best_key is None or key < best_key:
                best_key, best_index, best_basis = key, index, basis

    operator = representatives[best_index]
    support = (representative_codes[best_index] != 0).astype(int)

    # Step 2: parity checks = an independent set of stabilizers readable in the chosen basis
    readable = np.flatnonzero(_readable_in_basis(group_codes, best_basis))
    readable_supports = (group_codes[readable] != 0).astype(int)
    # Sort by weight first so that the greedy independent subset prefers low-weight checks
    order = np.argsort(readable_supports.sum(axis=1), kind="stable")
    readable, readable_supports = readable[order], readable_supports[order]
    independent = _gf2_independent_rows(readable_supports)
    checks = readable_supports[independent].reshape(len(independent), code.n)
    check_signs = np.array([_sign(group[int(readable[j])]) for j in independent], dtype=int)

    # Step 3: lookup-table decoder that corrects up to floor((d-1)/2) flipped bits (at least 1).
    # Syndromes whose minimum-weight corrections disagree on the logical outcome map to None, and
    # syndromes not reached within the weight limit are missing; both are discarded by "correct".
    decoder = generate_readout_lookup_table(checks, max_weight=max(1, (code.d - 1) // 2), logical=support)

    return ReadoutPlan(
        logical=logical,
        basis="".join(_PAULI_CHARS[c] for c in best_basis),
        operator=operator,
        support=support,
        sign=_sign(operator),
        checks=checks,
        check_signs=check_signs,
        decoder=decoder,
    )


###################
##### Results #####
###################

def bloch_vector(state) -> np.ndarray:
    """Bloch vector of a single-qubit state (Qiskit label such as "+", Statevector, DensityMatrix or array)."""
    if isinstance(state, str):
        state = Statevector.from_label(state)
    rho = DensityMatrix(state).data
    return np.array([np.trace(rho @ _SIGMA[p]).real for p in LOGICAL_PAULIS])


@dataclass
class TomographyResult:
    """
    Reconstructed logical state.

    All arrays are ordered as LOGICAL_PAULIS = (X, Y, Z). A component is NaN when every shot of that
    basis was discarded by the decoder (possible with decode="detect" or "correct").
    """

    bloch: np.ndarray            # (<X_L>, <Y_L>, <Z_L>)
    bloch_stderr: np.ndarray     # binomial standard error of each component
    shots: np.ndarray            # shots taken per basis
    kept: np.ndarray             # shots surviving post-selection per basis
    method: str                  # readout method, "transversal" or "ancilla"
    decode: str                  # decode mode actually used

    @property
    def acceptance(self):
        """Fraction of shots kept per basis."""
        return self.kept / self.shots

    @property
    def rho(self) -> DensityMatrix:
        """Linear-inversion estimate (I + r.sigma)/2. Unbiased, but may be slightly unphysical (|r| > 1)."""
        return _bloch_to_density_matrix(self.bloch)

    @property
    def rho_physical(self) -> DensityMatrix:
        """Closest physical state: the Bloch vector is scaled back onto the sphere if it lies outside."""
        return _bloch_to_density_matrix(self.bloch / max(1.0, np.linalg.norm(self.bloch)))

    @property
    def purity(self):
        """Tr(rho^2) = (1 + |r|^2) / 2 of the linear-inversion estimate."""
        return (1 + float(self.bloch @ self.bloch)) / 2

    def fidelity(self, target):
        """
        Fidelity with a *pure* target state, returned as (F, stderr).

        F = <t|rho|t> = (1 + r.t)/2, where t is the target's Bloch vector. F is linear in the data,
        so it is unbiased and its error follows directly from the per-component standard errors.
        """
        t = bloch_vector(target)
        if not np.isclose(np.linalg.norm(t), 1, atol=1e-8):
            raise ValueError("fidelity() needs a pure target state; use fidelity_physical() for mixed targets")
        F = (1 + float(self.bloch @ t)) / 2
        stderr = float(np.sqrt(np.sum((t * self.bloch_stderr) ** 2))) / 2
        return F, stderr

    def fidelity_physical(self, target):
        """Uhlmann fidelity between the physical estimate and any (pure or mixed) target."""
        if np.isnan(self.bloch).any():
            raise ValueError("Bloch vector has a NaN component (every shot of a basis was discarded)")
        if isinstance(target, str):
            target = Statevector.from_label(target)
        return float(state_fidelity(self.rho_physical, target))


######################
##### Tomography #####
######################

class LogicalStateTomography:
    """
    Logical state tomography of one code block.

    Args:
        code: the code the logical qubit is in *when it is measured*.
        data_qubits: circuit qubit indices holding the block; data_qubits[i] is code qubit i.
            Defaults to the first code.n qubits of the circuit.
        method: "transversal" - destructively measure every data qubit in a product basis and compute
                    the logical operator and the stabilizer checks classically (fault-tolerant readout).
                "ancilla" - phase-kickback measurement of the logical operator onto one fresh ancilla
                    (non-destructive but not fault tolerant and gives no checks, so decode is forced to "raw").
        postselect: optional rule(registers, circuit) -> bool that a shot must pass to be kept (see the module
            docstring, "Post-selection"). Rejected shots are discarded in every decode mode, like "ps_" registers.
    """

    def __init__(self, code: LogicalCode, data_qubits=None, method="transversal", postselect=None):
        if method not in READOUT_METHODS:
            raise ValueError(f"Unknown readout method '{method}'")
        self.code = code
        self.method = method
        self.postselect = postselect

        if data_qubits is None:
            self.data_qubits = list(range(code.n))
        else:
            self.data_qubits = [int(q) for q in data_qubits]
        if len(self.data_qubits) != code.n:
            raise ValueError(f"Expected {code.n} data qubits, got {len(self.data_qubits)}")

        # The stabilizer group is shared by the three plans, so build it once
        group = code.stabilizer_group()
        self.plans = {p: plan_readout(code, p, group) for p in LOGICAL_PAULIS}

    ##### Circuits

    def measurement_circuit(self, circuit: QuantumCircuit, logical: str) -> QuantumCircuit:
        """
        Copy of `circuit` with the readout of one logical Pauli appended (classical register "tomo").

        Gates are added with QuantumCircuit's own methods (e.g. QuantumCircuit.h(qc, ...)) rather than
        qc.h(...), because LogicalCircuit in CodeSwitching.py overrides h/x/s/... with logical gates.
        """
        plan = self.plans[logical]
        qc = copy.deepcopy(circuit)
        data = [qc.qubits[q] for q in self.data_qubits]
        QuantumCircuit.barrier(qc)

        if self.method == "transversal":
            self._append_transversal_readout(qc, data, plan)
        else:
            self._append_ancilla_readout(qc, data, plan)
        return qc

    def _append_transversal_readout(self, qc, data, plan):
        """Rotate each data qubit into its basis (X: H, Y: Sdg then H) and measure all of them."""
        creg = ClassicalRegister(self.code.n, name="tomo")
        qc.add_register(creg)
        for qubit, basis in zip(data, plan.basis):
            if basis == "Y":
                QuantumCircuit.sdg(qc, qubit)
            if basis == "X" or basis == "Y":
                QuantumCircuit.h(qc, qubit)
        QuantumCircuit.measure(qc, data, creg)

    def _append_ancilla_readout(self, qc, data, plan):
        """H on ancilla, controlled-P on every qubit of the logical operator, H, measure the ancilla."""
        areg = AncillaRegister(1, name="tomo_a")
        creg = ClassicalRegister(1, name="tomo")
        qc.add_register(areg, creg)
        controlled_gates = {"X": QuantumCircuit.cx, "Y": QuantumCircuit.cy, "Z": QuantumCircuit.cz}

        QuantumCircuit.h(qc, areg[0])
        for qubit, pauli_char in zip(data, _pauli_string(plan.operator)):
            if pauli_char != "I":
                controlled_gates[pauli_char](qc, areg[0], qubit)
        QuantumCircuit.h(qc, areg[0])
        QuantumCircuit.measure(qc, areg[0], creg[0])

    def circuits(self, circuit):
        """The three readout circuits, keyed by logical Pauli."""
        return {p: self.measurement_circuit(circuit, p) for p in LOGICAL_PAULIS}

    ##### Execution

    def measure(self, circuit, shots=4096, backend=None, noise_model=None, seed=None, executor=None, **run_options):
        """
        Run the three readout circuits.

        Defaults to AerSimulator (with `noise_model` if given). Returns
        {logical: {tomo-register bitstring: count}}, with the counts of all other registers marginalised out.
        Shots rejected by a post-selection register (see POSTSELECT_PREFIX) are counted under the key REJECTED.

        executor: optional callable (circuits, shots=..., seed=...) -> list of Qiskit counts dicts, one per
            circuit. It replaces transpilation and execution entirely, e.g. MagicStateInjection.ideal_delivery_executor
            or hardware_tomography.sampler_executor (IBM hardware: IBM backends no longer accept backend.run).
        """
        if executor is not None:
            circuits = self.circuits(circuit)
            all_counts = executor(list(circuits.values()), shots=shots, seed=seed)
            return {p: self.marginal(counts, circuits[p]) for p, counts in zip(LOGICAL_PAULIS, all_counts)}

        if backend is None:
            from qiskit_aer import AerSimulator
            if noise_model is not None:
                backend = AerSimulator(noise_model=noise_model)
            else:
                backend = AerSimulator()
        elif noise_model is not None:
            run_options["noise_model"] = noise_model
        if seed is not None:
            run_options["seed_simulator"] = seed

        circuits = self.circuits(circuit)
        transpiled = transpile(list(circuits.values()), backend)
        result = backend.run(transpiled, shots=shots, **run_options).result()

        return {p: self.marginal(result.get_counts(i), circuits[p]) for i, p in enumerate(LOGICAL_PAULIS)}

    def marginal(self, counts, circuit=None):
        """
        Counts of the "tomo" register alone, with every other classical register marginalised out.

        counts: Qiskit counts of one measurement circuit, keys with space-separated registers (last-added first).
        If `circuit` (the measurement circuit the counts came from) is given, shots in which a post-selection
        register (name starting with POSTSELECT_PREFIX) holds a 1, or that fail this tomography's `postselect`
        rule, are collected under the key REJECTED. Use it to post-process counts gathered elsewhere (e.g. from
        hardware jobs): data = {p: tomo.marginal(counts[p], circuits[p])} goes straight into reconstruct().
        """
        return self._tomo_marginal(counts, circuit, self.postselect)

    @staticmethod
    def _tomo_marginal(counts, circuit=None, postselect=None):
        """marginal() without a LogicalStateTomography: `postselect` is the optional rule(registers, circuit)."""
        # Counts keys are space-separated registers, the last-added first; "tomo" was added last
        names, prefixed = [], []
        if circuit is not None:
            names = [creg.name for creg in reversed(circuit.cregs)]
            prefixed = [i for i, name in enumerate(names) if name.startswith(POSTSELECT_PREFIX)]
        elif postselect is not None:
            raise ValueError("A postselect rule needs the circuit the counts came from")

        marginal = {}
        for key, count in counts.items():
            registers = key.split()
            rejected = any("1" in registers[i] for i in prefixed)
            if not rejected and postselect is not None:
                if len(registers) != len(names):
                    raise ValueError(f"Counts key '{key}' does not match the registers {names} of the circuit")
                rejected = not postselect(dict(zip(names, registers)), circuit)
            tomo_bits = REJECTED if rejected else registers[0]
            marginal[tomo_bits] = marginal.get(tomo_bits, 0) + count
        return marginal

    ##### Post-processing

    def _logical_outcome(self, plan, bitstring, decode):
        """
        Logical outcome bit (0 -> +1, 1 -> -1) of one shot, or None if the shot is discarded.

        The sign of the logical operator is applied here, so the outcome is the eigenvalue of the
        logical Pauli itself, not of its unsigned representative. Shots rejected by post-selection
        (key REJECTED) are discarded in every decode mode.
        """
        if bitstring == REJECTED:
            return None
        bits = np.array([int(b) for b in bitstring[::-1]], dtype=np.uint8)  # Qiskit bitstrings put bit 0 last
        sign_bit = int(plan.sign < 0)

        if self.method == "ancilla":
            return int(bits[0]) ^ sign_bit

        # A check is violated when its measured parity disagrees with the stabilizer's sign
        outcome = decode_readout(bits, plan.checks, plan.support, None if decode == "raw" else decode,
                                 plan.decoder, expected_syndrome=plan.check_signs < 0)
        return None if outcome is None else outcome ^ sign_bit

    def reconstruct(self, data, decode="correct") -> TomographyResult:
        """
        Turn counts from `measure` into a logical Bloch vector.

        decode (transversal readout only; the ancilla readout is always "raw"):
            "raw"     - logical parity as measured, the checks are ignored.
            "detect"  - discard every shot with a violated check (error detection / post-selection).
            "correct" - minimum-weight correction of the measured bits from the checks; shots whose
                        syndrome has no unambiguous minimum-weight explanation are discarded.
        The same `data` can be reconstructed with all three modes, so they can be compared shot for shot.
        """
        if decode not in DECODE_MODES:
            raise ValueError(f"Unknown decode mode '{decode}'")
        if self.method == "ancilla":
            decode = "raw"

        bloch, stderr, shots, kept = [], [], [], []
        for p in LOGICAL_PAULIS:
            plan = self.plans[p]
            n_plus, n_minus, n_total = 0, 0, 0
            for bitstring, count in data[p].items():
                n_total += count
                outcome = self._logical_outcome(plan, bitstring, decode)
                if outcome == 0:
                    n_plus += count
                elif outcome == 1:
                    n_minus += count

            # <P> = (N+ - N-) / N with binomial standard error sqrt((1 - <P>^2) / N)
            n_kept = n_plus + n_minus
            if n_kept:
                value = (n_plus - n_minus) / n_kept
                error = np.sqrt(max(0.0, 1 - value**2) / n_kept)
            else:
                value, error = float("nan"), float("nan")

            bloch.append(value)
            stderr.append(error)
            shots.append(n_total)
            kept.append(n_kept)
        return TomographyResult(np.array(bloch), np.array(stderr), np.array(shots), np.array(kept), self.method, decode)

    def run(self, circuit, shots=4096, decode="correct", **measure_options) -> TomographyResult:
        """measure + reconstruct in one call."""
        data = self.measure(circuit, shots=shots, **measure_options)
        return self.reconstruct(data, decode=decode)


##############################
##### Process tomography #####
##############################

def pauli_transfer_matrix(channel) -> np.ndarray:
    """
    4x4 real Pauli transfer matrix (PTM) of a single-qubit gate or channel, ordered (I, X, Y, Z).

    Entry [i, j] is Tr(P_i E(P_j)) / 2. Accepts anything Qiskit can turn into an Operator (a gate such
    as TGate(), a one-qubit circuit, a 2x2 unitary) or any Qiskit channel object (Choi, PTM, Kraus, ...).
    """
    if not isinstance(channel, QuantumChannel):
        channel = Operator(channel)
    ptm = PTM(channel).data
    if ptm.shape != (4, 4):
        raise ValueError("Expected a single-qubit gate or channel")
    return ptm.real


def _nearest_cptp(ptm, max_iterations=10000, tolerance=1e-12):
    """
    Closest completely positive, trace preserving (CPTP) map to a single-qubit PTM, in Frobenius norm.

    Uses Dykstra's alternating projections between the two convex sets:
        trace preserving    - the first row of the PTM is (1, 0, 0, 0);
        completely positive - the Choi matrix has no negative eigenvalues.
    The PTM and the Choi matrix are related by an orthogonal change of basis (up to a constant), so the
    closest point in one representation is also the closest point in the other.
    """
    def project_tp(matrix):
        matrix = matrix.copy()
        matrix[0] = (1, 0, 0, 0)
        return matrix

    def project_cp(matrix):
        choi = Choi(PTM(matrix)).data
        eigenvalues, eigenvectors = np.linalg.eigh((choi + choi.conj().T) / 2)
        choi = (eigenvectors * np.clip(eigenvalues, 0, None)) @ eigenvectors.conj().T
        return PTM(Choi(choi)).data.real

    x = project_tp(np.asarray(ptm, dtype=float))
    correction = np.zeros((4, 4))  # Dykstra's correction for the (non-affine) CP projection
    for _ in range(max_iterations):
        y = project_cp(x + correction)
        correction = x + correction - y
        x_next = project_tp(y)
        converged = np.abs(x_next - y).max() < tolerance
        x = x_next
        if converged:
            break
    return x


@dataclass
class ProcessTomographyResult:
    """
    Reconstructed logical process (single logical qubit).

    The process is stored as its Pauli transfer matrix (PTM), ordered (I, X, Y, Z):

        ptm = [[1, 0, 0, 0],        A state with Bloch vector r is mapped to R r + t.
               [t,    R    ]]       R (3x3) is the unital part and t (3,) the non-unital part.

    For an ideal unitary gate R is a rotation matrix and t = 0. Entries are NaN when a basis they
    depend on had every shot discarded by the decoder.
    """

    ptm: np.ndarray              # (4, 4) linear-inversion estimate
    ptm_stderr: np.ndarray       # (4, 4) standard error of each entry (the first row is exact, so 0)
    states: dict                 # {input label: TomographyResult of the output state}, in CARDINAL_STATES order
    method: str                  # readout method, "transversal" or "ancilla"
    decode: str                  # decode mode actually used

    @property
    def unital_part(self) -> np.ndarray:
        """R: the 3x3 block acting on the Bloch vector. Column j is the image of the j-th Bloch axis."""
        return self.ptm[1:, 1:]

    @property
    def nonunital_part(self) -> np.ndarray:
        """t: the output Bloch vector of the maximally mixed state. Zero for any unitary gate."""
        return self.ptm[1:, 0]

    @property
    def acceptance(self) -> dict:
        """Fraction of shots kept for each input state, averaged over the three readout bases."""
        return {label: float(result.acceptance.mean()) for label, result in self.states.items()}

    ##### Other representations of the same process

    @property
    def choi(self) -> Choi:
        """Choi matrix of the linear-inversion estimate (Qiskit normalisation, trace 2). May have negative eigenvalues."""
        self._require_complete()
        return Choi(PTM(self.ptm))

    @property
    def chi(self) -> Chi:
        """Chi (process) matrix of the linear-inversion estimate in the (I, X, Y, Z) basis (trace 2)."""
        self._require_complete()
        return Chi(PTM(self.ptm))

    @property
    def ptm_physical(self) -> np.ndarray:
        """
        PTM of the physical (completely positive, trace preserving) process closest to the estimate.

        The linear-inversion estimate is trace preserving by construction, but shot noise can make it
        slightly non completely positive (a negative Choi eigenvalue), just as it can push a Bloch
        vector outside the sphere. This returns the closest CPTP map in Frobenius norm; it equals
        `ptm` when the estimate is already physical. The process analogue of TomographyResult.rho_physical.
        """
        self._require_complete()
        return _nearest_cptp(self.ptm)

    @property
    def choi_physical(self) -> Choi:
        """Choi matrix of ptm_physical (positive semidefinite, trace 2)."""
        return Choi(PTM(self.ptm_physical))

    ##### Figures of merit

    def process_fidelity(self, target):
        """
        Process fidelity with a *unitary* target gate, returned as (F, stderr).

        F = Tr(ptm_target^T ptm) / 4, the overlap of the two Choi states. It is linear in the data,
        so it is unbiased (and can exceed 1 by shot noise), and its error follows directly from the
        per-entry standard errors: entries in different columns come from different experiments, and
        the non-unital column does not contribute because a unitary target has t = 0.
        """
        ideal = pauli_transfer_matrix(target)
        if not np.allclose(ideal.T @ ideal, np.eye(4), atol=1e-8):
            raise ValueError("process_fidelity() needs a unitary target; use process_fidelity_physical() otherwise")
        F = float(np.sum(ideal * self.ptm)) / 4
        stderr = float(np.sqrt(np.sum((ideal * self.ptm_stderr) ** 2))) / 4
        return F, stderr

    def average_gate_fidelity(self, target):
        """
        Average gate fidelity with a unitary target, returned as (F, stderr): F_avg = (2 F_process + 1) / 3.

        This is exactly the mean output-state fidelity over the six cardinal inputs, i.e. the number
        the module-level average_gate_fidelity() computes from the same shots and decode mode.
        """
        F, stderr = self.process_fidelity(target)
        return (2 * F + 1) / 3, 2 * stderr / 3

    def process_fidelity_physical(self, target):
        """Process fidelity between the physical estimate and any target gate or channel."""
        if not isinstance(target, QuantumChannel):
            target = Operator(target)
        return float(process_fidelity(self.choi_physical, target, require_cp=False, require_tp=False))

    ##### Diagnostics

    @property
    def linearity_chi2(self):
        """
        Consistency of the six outputs with a single linear map, returned as (chi2, degrees of freedom).

        The six inputs give 18 numbers for the 12 parameters of the PTM. The 6 spare numbers say that
        the midpoint (r(+P) + r(-P)) / 2 must be the same vector t for P = X, Y and Z. chi2 is the
        scatter of the three midpoints around their weighted mean, in units of their standard errors;
        for a linear process it is about its degrees of freedom (6). A much larger value means the
        process depends on the input in a way no single-qubit channel can, e.g. because post-selection
        ("detect"/"correct") kept a different fraction of shots for different inputs, or the input
        states were prepared with different errors.

        Each standard error is floored at 1/shots so that noiseless components (error 0) do not divide by zero.
        """
        self._require_complete()
        midpoints, variances = [], []
        for plus, minus in CARDINAL_PAIRS.values():
            a, b = self.states[plus], self.states[minus]
            midpoints.append((a.bloch + b.bloch) / 2)
            error_a = np.maximum(a.bloch_stderr, 1 / np.maximum(a.kept, 1))
            error_b = np.maximum(b.bloch_stderr, 1 / np.maximum(b.kept, 1))
            variances.append((error_a**2 + error_b**2) / 4)
        midpoints, weights = np.array(midpoints), 1 / np.array(variances)

        weighted_mean = (weights * midpoints).sum(axis=0) / weights.sum(axis=0)
        chi2 = float(np.sum(weights * (midpoints - weighted_mean) ** 2))
        return chi2, 6

    def _require_complete(self):
        if np.isnan(self.ptm).any():
            raise ValueError("PTM has NaN entries (every shot of some basis was discarded by the decoder)")


class LogicalProcessTomography:
    """
    Logical process tomography of a gate acting on one code block.

    Runs logical state tomography on the gate's output for each of the six logical cardinal input
    states and combines the six output Bloch vectors into a Pauli transfer matrix:

        column P of R = (r(+P) - r(-P)) / 2     for P = X, Y, Z  (pairs in CARDINAL_PAIRS)
        t             = mean of the six output Bloch vectors

    where r(+P) / r(-P) are the output Bloch vectors for the +1 / -1 eigenstate of logical P.

    The reconstructed process is everything between "nothing" and the readout: preparation of the
    cardinal state, the gate, and the readout itself (SPAM errors are included). Run it on the same
    preparation with the gate left out to see how much of the error is SPAM.

    Args:
        tomography: the LogicalStateTomography that reads out the block the logical qubit ends up in.
            It fixes the code, the data qubits and the readout method.
    """

    def __init__(self, tomography: LogicalStateTomography):
        self.tomography = tomography

    def measure(self, circuit_factory, shots=4096, seed=None, **measure_options):
        """
        Run the 18 circuits (6 inputs x 3 readout bases).

        circuit_factory(label) must return the circuit that prepares the logical cardinal state `label`
        (one of CARDINAL_STATES) and then applies the gate under test - the same interface as
        average_gate_fidelity. measure_options are passed to LogicalStateTomography.measure
        (backend, noise_model, executor, ...).

        seed: makes the run reproducible. Each input state gets its own seed derived from it, because
            simulating two inputs with the same seed gives them the same shot noise, and the error
            bars and linearity_chi2 assume the six experiments are independent.

        Returns {label: {logical Pauli: {tomo-register bitstring: count}}}.
        """
        data = {}
        for index, label in enumerate(CARDINAL_STATES):
            input_seed = None if seed is None else seed + 1000 * index
            data[label] = self.tomography.measure(circuit_factory(label), shots=shots, seed=input_seed, **measure_options)
        return data

    def reconstruct(self, data, decode="correct") -> ProcessTomographyResult:
        """
        Turn counts from `measure` into a ProcessTomographyResult.

        `decode` is the same as in LogicalStateTomography.reconstruct, and the same `data` can be
        reconstructed with all three modes.
        """
        states = {label: self.tomography.reconstruct(data[label], decode=decode) for label in CARDINAL_STATES}

        ptm, ptm_stderr = np.zeros((4, 4)), np.zeros((4, 4))
        ptm[0, 0] = 1.0  # trace preservation: every reconstructed output state has trace 1

        # Unital part: each column from the difference of the outputs of one +/- pair of inputs
        for column, (plus, minus) in enumerate(CARDINAL_PAIRS.values(), start=1):
            a, b = states[plus], states[minus]
            ptm[1:, column] = (a.bloch - b.bloch) / 2
            ptm_stderr[1:, column] = np.sqrt(a.bloch_stderr**2 + b.bloch_stderr**2) / 2

        # Non-unital part: the six inputs average to the maximally mixed state, so t is the mean output
        ptm[1:, 0] = np.mean([result.bloch for result in states.values()], axis=0)
        ptm_stderr[1:, 0] = np.sqrt(np.sum([result.bloch_stderr**2 for result in states.values()], axis=0)) / len(states)

        first = next(iter(states.values()))
        return ProcessTomographyResult(ptm, ptm_stderr, states, first.method, first.decode)

    def run(self, circuit_factory, shots=4096, decode="correct", **measure_options) -> ProcessTomographyResult:
        """measure + reconstruct in one call."""
        data = self.measure(circuit_factory, shots=shots, **measure_options)
        return self.reconstruct(data, decode=decode)


######################################
##### Gate-level figure of merit #####
######################################

def average_gate_fidelity(tomography, circuit_factory, ideal_gate, shots=4096, decode="correct", **measure_options):
    """
    Average fidelity of a logical gate from state tomography of the six cardinal input states.

    circuit_factory(label) must return the circuit that prepares the logical cardinal state `label`
    (one of CARDINAL_STATES) and then applies the gate under test. The six Pauli eigenstates form a
    state 2-design, so the mean of their output-state fidelities equals the Haar-average gate fidelity.
    This number includes state-preparation and measurement (SPAM) error: run it with the gate replaced
    by the identity to get the SPAM baseline.

    LogicalProcessTomography takes the same circuits and gives the full process instead of this one
    number; ProcessTomographyResult.average_gate_fidelity is the same quantity computed from the PTM.

    `decode` may be a single mode or a list of modes; all modes are evaluated on the same shots.
    Returns {decode: {"average": (F, stderr), "states": {label: (F, stderr)}, "acceptance": float}}.
    """
    ideal = Operator(ideal_gate)
    modes = [decode] if isinstance(decode, str) else list(decode)
    out = {mode: {"states": {}, "acceptance": []} for mode in modes}

    for label in CARDINAL_STATES:
        target = Statevector.from_label(label).evolve(ideal)
        data = tomography.measure(circuit_factory(label), shots=shots, **measure_options)
        for mode in modes:
            result = tomography.reconstruct(data, decode=mode)
            out[mode]["states"][label] = result.fidelity(target)
            out[mode]["acceptance"].append(result.acceptance.mean())

    for mode in modes:
        fidelities = np.array([F for F, _ in out[mode]["states"].values()])
        errors = np.array([err for _, err in out[mode]["states"].values()])
        # Mean of independent estimates: stderr = sqrt(sum of variances) / count
        out[mode]["average"] = (float(fidelities.mean()), float(np.sqrt(np.sum(errors**2))) / len(errors))
        out[mode]["acceptance"] = float(np.mean(out[mode]["acceptance"]))
    return out
