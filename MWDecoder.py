import numpy as np
from itertools import combinations, product

def generate_errors(n, weight):
    for support in combinations(range(n), weight):
        for paulis in product([(1, 0), (1, 1), (0, 1)], repeat=weight):

            error = np.zeros((2, n), dtype=np.uint8)

            for q, (x, z) in zip(support, paulis):
                error[:, q] = (x, z)

            yield error

def generate_quantum_lookup_table(G, max_weight=None):
    G_x, G_z = G.astype(np.uint8)
    r, n = G_x.shape

    if max_weight is None:
        max_weight = n

    lookup = {}

    for weight in range(max_weight + 1):
        for error in generate_errors(n, weight):
            e_x, e_z = error

            syndrome = (G_x @ e_z + G_z @ e_x) % 2
            key = tuple(syndrome)

            if key not in lookup:
                lookup[key] = error

            # Stop once every possible syndrome is represented
            if len(lookup) == 2**r:
                return lookup

    return lookup

def generate_readout_lookup_table(H, max_weight=None, logical=None):
    """
    Minimum-weight lookup table for bit flips of a classical readout: syndrome -> flip pattern.

    Flip patterns are enumerated from weight 0 upwards and the first one to reach a syndrome is kept.
    If `logical` (0/1 vector: the bits whose parity is the logical outcome) is given, a syndrome whose
    minimum-weight patterns disagree on that parity is ambiguous and maps to None instead of a guess.
    """
    H = np.asarray(H, dtype=np.uint8)
    r, n = H.shape

    lookup = {}

    if max_weight is None:
        max_weight = n

    for weight in range(max_weight + 1):
        logical_flips = {}  # Logical parities of every pattern behind the syndromes first seen at this weight

        for support in combinations(range(n), weight):

            error = np.zeros(n, dtype=np.uint8)
            error[list(support)] = 1

            key = tuple((H @ error % 2).tolist())

            if key not in lookup:
                lookup[key] = error
                logical_flips[key] = set()
            if logical is not None and key in logical_flips:
                logical_flips[key].add(int(logical @ error) % 2)

        for key, flips in logical_flips.items():
            if len(flips) > 1:
                lookup[key] = None

        # Stop once every possible syndrome is represented
        if len(lookup) == 2**r:
            break

    return lookup

def decode_readout(bits, H, logical, decoding_type=None, lookup_table=None, expected_syndrome=0):
    """
    Logical outcome bit of one shot (parity of `bits` over `logical`), or None if the shot is discarded.

    decoding_type:
        None      - parity as measured, the checks H are ignored.
        "detect"  - discard the shot if any check differs from expected_syndrome.
        "correct" - flip the bits lookup_table (from generate_readout_lookup_table) assigns to the
                    syndrome; discard the shot if the syndrome is missing from the table or ambiguous.
    """
    if decoding_type not in (None, "detect", "correct"):
        raise ValueError(f"Unknown decoding type '{decoding_type}'")

    if decoding_type is not None:
        syndrome = (H @ bits % 2) ^ expected_syndrome
        if decoding_type == "detect":
            if np.any(syndrome):
                return None
        else:
            error = lookup_table.get(tuple(syndrome.tolist()))
            if error is None:
                return None
            bits = bits ^ error

    return int(logical @ bits) % 2
