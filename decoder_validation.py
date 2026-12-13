"""Exhaustive validation and comparison of the two readout decoders in MWDecoder.py.

Both decoders correct a measured bit string with the minimum-weight flip pattern that explains its
syndrome (generate_readout_lookup_table). They differ only on a *tied* syndrome, one whose lightest
explanations disagree on the logical value:

    original  generate_readout_lookup_table(H, max_weight): keeps the first lightest pattern found,
              i.e. silently guesses (get_logical_counts(..., discard_ambiguous=False));
    new       generate_readout_lookup_table(H, max_weight, logical): maps the syndrome to None and
              the shot is discarded (get_logical_counts default).

For the Steane and [[10,1,2]] codes, in the X, Y and Z readout bases, every codeword is combined with
every bit-flip pattern of every weight, so every possible measured string is decoded by both.

 1. Circuit model. The codewords come from exact simulation of the encoding circuits and must be
    exactly the zero-syndrome strings of the reference parity checks (built from Library.py).
 2. Reference. Brute force over all 2^n flip patterns gives, per syndrome, the lightest weight and
    the logical parities of the lightest patterns. It shares no code with MWDecoder.py.
 3. Raw readout and detect: every pattern with a non-zero syndrome is discarded, at any weight.
 4. Both correction rules, for weight limits 0, 1, 2 and unlimited:
      new       matches the reference on every string; corrects every correctable pattern at every
                weight; discards ties; never wrong when the error is a lightest explanation of its
                syndrome.
      original  matches the reference everywhere except on ties, where it commits to one logical
                class, so it is wrong on a lightest explanation exactly when a tie is reachable.
      both      identical outside the ties; every changed outcome is a discard by the new rule; the
                new rule is wrong only where the original is also wrong.
    Printed: the tied syndromes, the outcome of every flip pattern by weight for each method, and
    exact acceptance and logical error rates under independent bit flips.
 5. MWDecoder tables called directly, with and without `logical`, and decode_readout with
    expected_syndrome.
 6. Error handling of get_logical_counts.
 7. End to end: every single-qubit X, Y and Z injected before logical_measure in the real circuit,
    decoded by both rules.

Run:  python decoder_validation.py [-v]        exit code 0 only if every check passes.
"""
import inspect
import itertools
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import Library as Lib
import MWDecoder
from CodeSwitching import LogicalCircuit

VERBOSE = "-v" in sys.argv[1:]
N_DATA = 10                     # logical_measure always measures all ten data qubits
LOGICAL_QUBITS = 7              # the logical outcome is the parity of measured bits 0-6 in both codes
CODES = {"steane": (Lib.steane["stabilizer_tableau"], 7), "ten_one_two": (Lib.ten_one_two["stabilizer_tableau"], 10)}
BASES = ("Z", "X", "Y")
WEIGHT_LIMITS = (0, 1, 2, None)
RULES = {"original": False, "new": True}     # value of get_logical_counts' discard_ambiguous
P_VALUES = (0.001, 0.01, 0.05)               # bit-flip probabilities for the exact error-rate table
R = np.sqrt(0.5)
EIGENSTATE = {"Z": ((1, 0), (0, 1)), "X": ((R, R), (R, -R)), "Y": ((R, R * 1j), (R, -R * 1j))}  # amplitudes on |0>_L, |1>_L

# Outcome of a measured string: logical value 0/1 or DISCARD. Effect of a flip pattern: RIGHT, WRONG or DISCARD
DISCARD, UNSPECIFIED = -1, -2
RIGHT, WRONG = 0, 1

failures = []


def check(ok, name, detail=""):
    """Record one check. Failures are printed always, passes only with -v."""
    ok = bool(ok)
    if not ok:
        failures.append(name)
    if VERBOSE or not ok:
        print(f"    [{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else ': ' + detail}")
    return ok


def bits_of(index, n):
    """Integer -> bit array with qubit 0 first (bit q of the integer is qubit q)."""
    return np.array([(index >> q) & 1 for q in range(n)], dtype=np.uint8)


def qiskit_string(index):
    """Integer -> counts key as Qiskit prints it (qubit 0 is the last character)."""
    return format(index, f"0{N_DATA}b")


def limit_name(limit):
    return "unlimited" if limit is None else str(limit)


def method_name(key):
    return key if isinstance(key, str) else f"{key[0]}, max weight {limit_name(key[1])}"


def qubits(pattern):
    """Flip pattern -> '{0,4}'."""
    return "{" + ",".join(map(str, np.flatnonzero(pattern))) + "}"


def by_weight(counts):
    """'w1: 7, w2: 21' for the non-zero entries of a per-weight count vector."""
    return ", ".join(f"w{w}: {c}" for w, c in enumerate(counts) if c) or "none"


# ---------------------------------------------------------------------------------------------------
# Reference, independent of MWDecoder.py
# ---------------------------------------------------------------------------------------------------

def reference_checks(tableau, basis):
    """
    Independent parity checks of a transversal readout in `basis`: the supports of every element of
    the stabilizer group built from only that Pauli and identities, reduced to independent rows.
    """
    n = len(tableau[0])
    x = np.array([[c in "XY" for c in row] for row in tableau], dtype=np.uint8)
    z = np.array([[c in "ZY" for c in row] for row in tableau], dtype=np.uint8)

    rows = []
    for coeffs in itertools.product((0, 1), repeat=len(tableau)):
        gx, gz = np.array(coeffs) @ x % 2, np.array(coeffs) @ z % 2
        readable = {"Z": not gx.any(), "X": not gz.any(), "Y": np.array_equal(gx, gz)}[basis]
        if readable and (gx | gz).any():
            rows.append(gx | gz)

    independent = []            # greedy GF(2) elimination, pivots kept as integers
    pivots = {}
    for row in sorted(rows, key=lambda r: int(r.sum())):
        reduced = int("".join(map(str, row)), 2)
        while reduced and reduced.bit_length() in pivots:
            reduced ^= pivots[reduced.bit_length()]
        if reduced:
            pivots[reduced.bit_length()] = reduced
            independent.append(row)
    return np.array(independent, dtype=np.uint8).reshape(len(independent), n)


class Reference:
    """Brute-force minimum-weight decoder over all 2^n flip patterns of one readout."""

    def __init__(self, H, n):
        self.H, self.n, self.r = H, n, H.shape[0]
        self.patterns = np.array([bits_of(i, n) for i in range(2 ** n)], dtype=np.uint8)
        self.weight = self.patterns.sum(axis=1).astype(int)
        self.parity = (self.patterns[:, :LOGICAL_QUBITS].sum(axis=1) % 2).astype(int)
        self.syndrome = (self.patterns @ H.T % 2).astype(int) @ (1 << np.arange(self.r))

        n_syndromes = 2 ** self.r
        self.min_weight = np.full(n_syndromes, n + 1)
        np.minimum.at(self.min_weight, self.syndrome, self.weight)
        self.lightest = self.weight == self.min_weight[self.syndrome]   # lightest explanations of their syndrome
        # Number of lightest patterns per syndrome with logical parity 0 and with parity 1
        self.ties = np.zeros((n_syndromes, 2), dtype=int)
        np.add.at(self.ties, (self.syndrome[self.lightest], self.parity[self.lightest]), 1)
        self.ambiguous = (self.ties > 0).all(axis=1)
        self.correction_parity = (self.ties[:, 1] > 0).astype(int)    # only meaningful if not ambiguous

        logical_flips = self.weight[(self.syndrome == 0) & (self.parity == 1)]
        self.distance = int(logical_flips.min())                      # lightest undetectable logical flip
        self.t = (self.distance - 1) // 2
        self.codewords = np.flatnonzero(self.syndrome == 0)

    def cap(self, max_weight):
        return self.n if max_weight is None else max_weight

    def expected(self, mode, max_weight=None, discard_ambiguous=True):
        """
        Outcome of every bit string (0, 1 or DISCARD) under the specification. With
        discard_ambiguous=False the outcome on a tied syndrome is UNSPECIFIED (checked separately).
        """
        raw = self.parity.copy()
        if mode is None:
            return raw
        if mode == "detect":
            return np.where(self.syndrome == 0, raw, DISCARD)
        s = self.syndrome
        out = raw ^ self.correction_parity[s]
        out = np.where(self.ambiguous[s], DISCARD if discard_ambiguous else UNSPECIFIED, out)
        return np.where(self.min_weight[s] > self.cap(max_weight), DISCARD, out)


# ---------------------------------------------------------------------------------------------------
# The decoders under test, through the public API
# ---------------------------------------------------------------------------------------------------

def decoded_outcomes(lc, n, basis, mode, max_weight=None, discard_ambiguous=True):
    """
    get_logical_counts applied to each of the 2^10 measured strings on its own. Returns the outcome
    of every n-bit string (0, 1, DISCARD) and whether the bits beyond n were ignored.
    """
    kwargs = {"decoding_type": mode, "measurement_basis": basis, "max_weight_decoding": max_weight,
              "discard_ambiguous": discard_ambiguous}
    out = np.empty(2 ** N_DATA, dtype=int)
    for index in range(2 ** N_DATA):
        counts = lc.get_logical_counts({qiskit_string(index): 1}, **kwargs)
        kept = (counts["0"], counts["1"])
        if kept not in ((0, 0), (1, 0), (0, 1)):
            raise AssertionError(f"one shot in, counts {counts} out")
        out[index] = DISCARD if kept == (0, 0) else kept[1]

    spectators_ignored = np.array_equal(out, out[np.arange(2 ** N_DATA) % 2 ** n])
    return out[:2 ** n], spectators_ignored


def effect_of(ref, outcome):
    """
    Effect of every flip pattern (RIGHT, WRONG or DISCARD), from the outcomes of all codewords with
    that pattern applied, and whether the effect is the same for every codeword.
    """
    truth = ref.parity[ref.codewords][:, None]
    measured = outcome[ref.codewords[:, None] ^ np.arange(2 ** ref.n)[None, :]]
    effect = np.where(measured == DISCARD, DISCARD, (measured != truth).astype(int))
    return effect[0], bool((effect == effect[0]).all())


def per_weight(ref, mask):
    return np.bincount(ref.weight[mask], minlength=ref.n + 1)


def noise_rates(ref, effect, p):
    """Exact acceptance and P(wrong | kept) under independent bit flips with probability p."""
    probability = p ** ref.weight * (1 - p) ** (ref.n - ref.weight)
    kept = probability[effect != DISCARD].sum()
    wrong = probability[effect == WRONG].sum()
    return kept, (wrong / kept if kept else float("nan"))


# ---------------------------------------------------------------------------------------------------
# 1. Circuit model
# ---------------------------------------------------------------------------------------------------

def measurement_tail(basis):
    """The basis change of logical_measure, without the measurements."""
    lc = LogicalCircuit()
    lc.logical_measure(basis)
    return lc.remove_final_measurements(inplace=False)


def measured_support(state, n):
    """Set of n-bit outcome strings (as integers) with non-zero probability, and whether they are uniform."""
    probabilities = state.probabilities_dict(qargs=list(range(N_DATA)))
    kept = {key: p for key, p in probabilities.items() if p > 1e-9}
    support = {int(key, 2) % 2 ** n for key in kept}
    return support, np.allclose(list(kept.values()), 1 / len(kept))


def validate_circuit_model(n, basis, ref, encoded, tail):
    for value, (a, b) in enumerate(EIGENSTATE[basis]):
        state = Statevector(a * encoded[0].data + b * encoded[1].data).evolve(tail)
        support, uniform = measured_support(state, n)
        model = set(np.flatnonzero((ref.syndrome == 0) & (ref.parity == value)).tolist())
        check(support == model and uniform, f"circuit: eigenvalue {value} gives exactly the {len(model)} codewords of logical value {value}",
              f"{len(support)} strings measured, {len(support & model)} of them in the model, uniform={uniform}")


# ---------------------------------------------------------------------------------------------------
# 3. and 4. Exhaustive raw / detect / correct, both rules
# ---------------------------------------------------------------------------------------------------

def validate_modes(lc, n, basis, ref):
    """Decode every string with every method. Returns {method key: effect of every flip pattern}."""
    effects = {}
    s = ref.syndrome

    def run(key, expected, **kwargs):
        label = method_name(key)
        try:
            outcome, spectators_ignored = decoded_outcomes(lc, n, basis, **kwargs)
        except Exception as exc:
            check(False, f"{label}: runs", f"{type(exc).__name__}: {exc}")
            return None
        if n < N_DATA:
            check(spectators_ignored, f"{label}: bits {n}-{N_DATA - 1} are ignored")
        specified = expected != UNSPECIFIED
        mismatch = np.flatnonzero(specified & (outcome != expected))
        detail = ""
        if len(mismatch):
            i = mismatch[0]
            detail = (f"{len(mismatch)} strings differ, e.g. bits {''.join(map(str, bits_of(i, n)))} "
                      f"-> {outcome[i]}, expected {expected[i]} ({DISCARD} = discarded)")
        scope = f"all {2 ** n} strings" if specified.all() else f"all {int(specified.sum())} strings outside tied syndromes"
        check(not len(mismatch), f"{label}: matches the reference on {scope}", detail)
        effect, independent = effect_of(ref, outcome)
        check(independent, f"{label}: the outcome depends only on the flip pattern, not on the codeword")
        effects[key] = effect
        return effect

    run("raw", ref.expected(None), mode=None)

    # Detect: capability = every pattern with a non-zero syndrome, at any weight
    effect = run("detect", ref.expected("detect"), mode="detect")
    if effect is not None:
        missed = (s != 0) & (effect != DISCARD)
        check(not missed.any(), "detect: every pattern with a non-zero syndrome is discarded, at every weight",
              f"not discarded: {by_weight(per_weight(ref, missed))}")
        check(not ((s == 0) & (ref.parity == 0) & (effect != RIGHT)).any(), "detect: every harmless pattern is kept with the right value")
        check(not ((effect == WRONG) & (ref.weight < ref.distance)).any(),
              f"detect: no pattern below the readout distance {ref.distance} gives a wrong value")

    for limit in WEIGHT_LIMITS:
        beyond = ref.min_weight[s] > ref.cap(limit)
        tied = ref.ambiguous[s] & ~beyond
        tied_syndromes = np.unique(s[tied])
        correctable = ~beyond & ~tied & (ref.parity == ref.correction_parity[s])

        # New rule: ties discarded
        name = method_name(("new", limit))
        new = run(("new", limit), ref.expected("correct", limit), mode="correct", max_weight=limit, discard_ambiguous=True)
        if new is not None:
            lost = correctable & (new != RIGHT)
            check(not lost.any(), f"{name}: every correctable pattern is corrected, at every weight",
                  f"not corrected: {by_weight(per_weight(ref, lost))}")
            guessed = (tied | beyond) & (new != DISCARD)
            check(not guessed.any(), f"{name}: tied and out-of-limit syndromes are discarded, never guessed",
                  f"decoded anyway: {by_weight(per_weight(ref, guessed))}")
            check(not ((new == WRONG) & (ref.weight <= ref.t)).any(), f"{name}: no pattern of weight <= {ref.t} gives a wrong value")
            lightest_wrong = ref.lightest & (new == WRONG)
            check(not lightest_wrong.any(), f"{name}: never wrong when the error is a lightest explanation of its syndrome",
                  f"wrong: {by_weight(per_weight(ref, lightest_wrong))}")

        # Original rule: first lightest pattern found
        name = method_name(("original", limit))
        original = run(("original", limit), ref.expected("correct", limit, discard_ambiguous=False),
                       mode="correct", max_weight=limit, discard_ambiguous=False)
        if original is None:
            continue
        guesses = 0
        for syndrome in tied_syndromes:
            members = s == syndrome
            # A guess on syndrome s means effect = parity(e) xor k_s with one constant k_s for every e
            committed = len(set((original[members] ^ ref.parity[members]).tolist())) == 1
            guesses += committed and not (original[members] == DISCARD).any()
        check(guesses == len(tied_syndromes), f"{name}: guesses one logical class on each of the {len(tied_syndromes)} tied syndromes",
              f"{len(tied_syndromes) - guesses} tied syndromes not guessed")
        lightest_wrong = ref.lightest & (original == WRONG)
        check(lightest_wrong.any() == bool(len(tied_syndromes)),
              f"{name}: wrong on a lightest explanation exactly when a tied syndrome is reachable "
              f"({int(lightest_wrong.sum())} such patterns: {by_weight(per_weight(ref, lightest_wrong))})")

        # Direct comparison of the two rules
        if new is None:
            continue
        name = f"original vs new, max weight {limit_name(limit)}"
        changed = original != new
        check(not (changed & ~tied).any(), f"{name}: identical outside the tied syndromes")
        check(not (changed & (new != DISCARD)).any(), f"{name}: every changed outcome is a discard by the new rule")
        check(not ((new == WRONG) & (original != WRONG)).any(), f"{name}: the new rule is wrong only where the original is also wrong")

    return effects


# ---------------------------------------------------------------------------------------------------
# 5. MWDecoder called directly
# ---------------------------------------------------------------------------------------------------

def syndrome_index(ref, key):
    return int(np.array(key, dtype=int) @ (1 << np.arange(ref.r)))


def validate_mwdecoder(ref):
    logical = (np.arange(ref.n) < LOGICAL_QUBITS).astype(np.uint8)

    for limit in WEIGHT_LIMITS:
        name = f"MWDecoder tables, max weight {limit_name(limit)}"
        try:
            original = MWDecoder.generate_readout_lookup_table(ref.H, max_weight=limit)
            new = MWDecoder.generate_readout_lookup_table(ref.H, max_weight=limit, logical=logical)
        except Exception as exc:
            check(False, f"{name}: runs", f"{type(exc).__name__}: {exc}")
            continue
        want = set(np.flatnonzero(ref.min_weight <= ref.cap(limit)).tolist())
        held = [{syndrome_index(ref, key) for key in table} for table in (original, new)]
        check(held[0] == want and held[1] == want, f"{name}: both hold exactly the {len(want)} syndromes reachable within the limit",
              f"without logical {len(held[0])}, with logical {len(held[1])}")

        bad = 0
        for key, flips in original.items():
            if flips is None:
                bad += 1
                continue
            flips = np.asarray(flips)
            bad += not (np.array_equal(ref.H @ flips % 2, np.array(key, dtype=int))
                        and flips.sum() == ref.min_weight[syndrome_index(ref, key)])
        check(bad == 0, f"{name}: without logical, every entry is a lightest pattern for its syndrome, ties included", f"{bad} bad entries")

        bad, n_tied = 0, 0
        for key, flips in new.items():
            if ref.ambiguous[syndrome_index(ref, key)]:
                n_tied += 1
                bad += flips is not None
            else:
                bad += flips is None or not np.array_equal(flips, original.get(key))
        check(bad == 0, f"{name}: with logical, identical to the table without it except that the {n_tied} tied syndromes map to None",
              f"{bad} entries differ")

    # expected_syndrome: the checks of an error-free shot read e0 instead of 0 (stabilizers with a minus sign)
    table = MWDecoder.generate_readout_lookup_table(ref.H, logical=logical)
    bad = {"detect": 0, "correct": 0}
    expected = {mode: ref.expected(mode) for mode in bad}
    for e0 in range(2 ** ref.r):
        e0_bits = bits_of(e0, ref.r)
        shift = int(np.flatnonzero(ref.syndrome == e0)[0])       # any pattern with that syndrome
        for index in range(2 ** ref.n):
            for mode in bad:
                got = MWDecoder.decode_readout(ref.patterns[index], ref.H, logical, mode, table, expected_syndrome=e0_bits)
                want = expected[mode][index ^ shift]
                want = DISCARD if want == DISCARD else want ^ ref.parity[shift]
                bad[mode] += (DISCARD if got is None else got) != want
    for mode, count in bad.items():
        check(count == 0, f"decode_readout '{mode}': right for every string and every expected_syndrome", f"{count} mismatches")
    try:
        MWDecoder.decode_readout(ref.patterns[0], ref.H, logical, "Detect")
        check(False, "decode_readout: unknown decoding type raises ValueError")
    except ValueError:
        check(True, "decode_readout: unknown decoding type raises ValueError")


# ---------------------------------------------------------------------------------------------------
# 6. Error handling
# ---------------------------------------------------------------------------------------------------

def validate_error_handling():
    def raises(name, call):
        try:
            result = call()
            check(False, name, f"no error, returned {result}")
        except ValueError:
            check(True, name)
        except Exception as exc:
            check(False, name, f"raised {type(exc).__name__} instead of ValueError: {exc}")

    counts = {"0" * N_DATA: 1}
    for code in CODES:
        lc = LogicalCircuit()
        lc.encode(code)
        raises(f"{code}: misspelled decoding type raises ValueError", lambda: lc.get_logical_counts(counts, decoding_type="Detect"))
        raises(f"{code}: invalid basis raises ValueError", lambda: lc.get_logical_counts(counts, decoding_type="detect", measurement_basis="z"))
    raises("no active code with decoding raises ValueError", lambda: LogicalCircuit().get_logical_counts(counts, decoding_type="detect"))


# ---------------------------------------------------------------------------------------------------
# 7. End to end with injected Paulis
# ---------------------------------------------------------------------------------------------------

def validate_injected_paulis(lc, n, basis, ref, encoded, tail, effects):
    """
    Every single-qubit Pauli before logical_measure on each logical eigenstate of the readout basis,
    decoded by both rules. Returns {method key: number of cases with a wrong logical value} and the
    number of cases.
    """
    methods = {"detect": {"decoding_type": "detect"}}
    for rule, discard in RULES.items():
        for limit in (None, 1):
            methods[(rule, limit)] = {"decoding_type": "correct", "max_weight_decoding": limit, "discard_ambiguous": discard}
    methods = {key: kwargs for key, kwargs in methods.items() if key in effects}

    bad_support = 0
    bad_decode, wrong, crashed = dict.fromkeys(methods, 0), dict.fromkeys(methods, 0), {}
    for value, (a, b) in enumerate(EIGENSTATE[basis]):
        state = Statevector(a * encoded[0].data + b * encoded[1].data)
        codewords = np.flatnonzero((ref.syndrome == 0) & (ref.parity == value))
        for pauli, qubit in itertools.product("XYZ", range(n)):
            error = QuantumCircuit(state.num_qubits)
            getattr(error, pauli.lower())(qubit)
            support, _ = measured_support(state.evolve(error).evolve(tail), N_DATA)

            flip = (1 << qubit) if pauli != basis else 0          # a Pauli flips the bit unless it is the measured one
            bad_support += {i % 2 ** n for i in support} != set((codewords ^ flip).tolist())

            counts = {qiskit_string(i): 1 for i in support}
            for key, kwargs in methods.items():
                if key in crashed:
                    continue
                try:
                    got = lc.get_logical_counts(counts, measurement_basis=basis, **kwargs)
                except Exception as exc:
                    crashed[key] = f"{type(exc).__name__}: {exc}"
                    continue
                effect = effects[key][flip]
                want = {"0": 0, "1": 0}
                if effect != DISCARD:
                    want[str(value ^ effect)] = len(support)
                bad_decode[key] += got != want
                wrong[key] += got[str(1 - value)] > 0

    cases = 2 * 3 * n
    check(bad_support == 0, f"injected Paulis: all {cases} cases measure codewords with the predicted bit flipped", f"{bad_support} cases differ")
    single_tied = bool(ref.ambiguous[ref.syndrome[ref.weight == 1]].any())
    for key in methods:
        name = f"injected Paulis, {method_name(key)}"
        if key in crashed:
            check(False, f"{name}: runs", crashed[key])
            continue
        check(bad_decode[key] == 0, f"{name}: all {cases} cases match the exhaustive string results", f"{bad_decode[key]} cases differ")
        if ref.distance < 2:
            continue        # no check sees a single flip, so every rule reads out like raw (covered above)
        if key == "detect" or key[0] == "new":
            check(wrong[key] == 0, f"{name}: a single Pauli never gives a wrong logical value", f"{wrong[key]} cases wrong")
        else:
            check((wrong[key] > 0) == single_tied, f"{name}: a single Pauli gives a wrong logical value exactly when a "
                  f"single flip has a tied syndrome ({wrong[key]} of {cases} cases wrong)")
    return wrong, cases


# ---------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------

def print_ties(ref):
    """The tied syndromes, their competing lightest explanations and the original rule's guess."""
    tied = sorted(np.flatnonzero(ref.ambiguous), key=lambda i: (ref.min_weight[i], i))
    uneven = sum(ref.ties[i, 0] != ref.ties[i, 1] for i in tied)
    print(f"    {2 ** ref.r} syndromes: {2 ** ref.r - len(tied)} with one lightest logical class, "
          f"{len(tied)} tied ({uneven} of them unevenly)")
    if not tied:
        return
    guesses = MWDecoder.generate_readout_lookup_table(ref.H)       # original rule, unlimited weight
    print("    tied syndromes: lightest flip patterns that keep | flip the logical value, and the original rule's guess")
    shown = 4
    for i in tied[:shown]:
        classes = []
        for parity in (0, 1):
            members = np.flatnonzero((ref.syndrome == i) & ref.lightest & (ref.parity == parity))
            listed = " ".join(qubits(ref.patterns[m]) for m in members[:3])
            classes.append(listed + (f" +{len(members) - 3}" if len(members) > 3 else ""))
        guess = np.asarray(guesses[tuple(bits_of(i, ref.r).tolist())])
        missed = "flip" if guess[:LOGICAL_QUBITS].sum() % 2 == 0 else "keep"
        print(f"      {''.join(map(str, bits_of(i, ref.r)))} (weight {ref.min_weight[i]}): keep {classes[0]} | flip {classes[1]}"
              f"  -> original applies {qubits(guess)}, wrong on every '{missed}' pattern")
    if len(tied) > shown:
        print(f"      ... and {len(tied) - shown} more")


def print_outcomes(ref, effects):
    """Outcome of every flip pattern by weight, for each method at unlimited correction weight."""
    methods = [("raw", "raw"), ("detect", "detect"), ("original", ("original", None)), ("new", ("new", None))]
    print("    every flip pattern on every codeword, by flip weight (unlimited correction weight; '.' = 0):")
    print(f"      {'flip weight':<20}" + "".join(f"{w:>5}" for w in range(ref.n + 1)))
    print(f"      {'patterns':<20}" + "".join(f"{c:>5}" for c in np.bincount(ref.weight, minlength=ref.n + 1)))
    for label, key in methods:
        if key not in effects:
            continue
        first = True
        for kind, value in (("right", RIGHT), ("discarded", DISCARD), ("wrong", WRONG)):
            if label == "raw" and kind == "discarded":
                continue
            counts = per_weight(ref, effects[key] == value)
            print(f"      {label if first else '':<9}{kind:<11}" + "".join(f"{c if c else '.':>5}" for c in counts))
            first = False


def print_differences(ref, effects):
    for limit in WEIGHT_LIMITS:
        original, new = effects.get(("original", limit)), effects.get(("new", limit))
        if original is None or new is None:
            continue
        saved = (original == WRONG) & (new == DISCARD)
        lost = (original == RIGHT) & (new == DISCARD)
        if not (saved.any() or lost.any()):
            print(f"    original -> new, max weight {limit_name(limit)}: identical")
            continue
        print(f"    original -> new, max weight {limit_name(limit)}: wrong -> discarded {int(saved.sum())} "
              f"({by_weight(per_weight(ref, saved))}); right -> discarded {int(lost.sum())} ({by_weight(per_weight(ref, lost))})")


def print_rates(ref, effects):
    print("    exact rates under independent bit flips with probability p: kept fraction, P(wrong | kept)")
    print(f"      {'':<10}" + "".join(f"{f'p = {p}':>22}" for p in P_VALUES))
    for label, key in (("raw", "raw"), ("detect", "detect"), ("original", ("original", None)), ("new", ("new", None))):
        if key in effects:
            cells = [noise_rates(ref, effects[key], p) for p in P_VALUES]
            print(f"      {label:<10}" + "".join(f"{kept:>12.2%} {rate:>9.2e}" for kept, rate in cells))


def section_result(before):
    n_failed = len(failures) - before
    print(f"    -> {'all checks passed' if n_failed == 0 else f'{n_failed} check(s) FAILED'}")


if __name__ == "__main__":
    if "discard_ambiguous" not in inspect.signature(LogicalCircuit.get_logical_counts).parameters:
        print("get_logical_counts has no discard_ambiguous option: the ambiguous-syndrome fix is missing, "
              "so the two decoders cannot be compared")
        sys.exit(1)
    print("Original decoder: first lightest flip pattern found (MWDecoder table without `logical`)")
    print("New decoder:      ties between the logical classes discarded (MWDecoder table with `logical`)")
    tails = {basis: measurement_tail(basis) for basis in BASES}
    summary = []

    for code, (tableau, n) in CODES.items():
        lc = LogicalCircuit()
        lc.encode(code)
        encoded = []
        for value in (0, 1):
            circuit = LogicalCircuit()
            circuit.encode(code, initial_state=value)
            encoded.append(Statevector(circuit))

        for basis in BASES:
            print(f"\n{code}, {basis} basis")
            before = len(failures)
            ref = Reference(reference_checks(tableau, basis), n)
            validate_circuit_model(n, basis, ref, encoded, tails[basis])
            effects = validate_modes(lc, n, basis, ref)
            validate_mwdecoder(ref)
            wrong, cases = validate_injected_paulis(lc, n, basis, ref, encoded, tails[basis], effects)

            print(f"    {ref.r} checks, {len(ref.codewords)} codewords, readout distance {ref.distance}, "
                  f"guaranteed correction of {ref.t} flip(s)")
            print_ties(ref)
            print_outcomes(ref, effects)
            print_differences(ref, effects)
            print_rates(ref, effects)
            section_result(before)

            row = [f"{code} {basis}", str(int(ref.ambiguous.sum()))]
            cells = {}
            for rule in RULES:
                effect = effects.get((rule, None))
                if effect is None:
                    break
                cells[rule] = (int((ref.lightest & (effect == WRONG)).sum()), wrong.get((rule, None)), noise_rates(ref, effect, 0.01)[1])
            if len(cells) == len(RULES):
                (lo, po, ro), (ln, pn, rn) = cells["original"], cells["new"]
                row += [f"{lo} / {ln}", f"{po} / {pn} of {cases}", f"{ro:.2e} / {rn:.2e}"]
                summary.append(row)

    print("\nerror handling")
    before = len(failures)
    validate_error_handling()
    section_result(before)

    print("\nSummary at unlimited correction weight, original / new:")
    header = ["readout", "tied", "lightest-pattern errors wrong", "single Paulis wrong", "P(wrong | kept) at p = 0.01"]
    widths = [15, 6, 31, 22, 30]
    print("  " + "".join(f"{h:>{w}}" if i else f"{h:<{w}}" for i, (h, w) in enumerate(zip(header, widths))))
    for row in summary:
        print("  " + "".join(f"{c:>{w}}" if i else f"{c:<{w}}" for i, (c, w) in enumerate(zip(row, widths))))

    if failures:
        print(f"\nFAILED: {len(failures)} check(s)")
        sys.exit(1)
    print("\nAll decoder checks passed")
