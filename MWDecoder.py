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

def generate_readout_lookup_table(H, max_weight=None):
    r, n = H.shape

    lookup = {}

    if max_weight is None:
        max_weight = n

    for weight in range(max_weight + 1):
        for support in combinations(range(n), weight):

            error = np.zeros(n, dtype=np.uint8)
            error[list(support)] = 1

            syndrome = H @ error % 2
            key = tuple(syndrome)

            if key not in lookup:
                lookup[key] = error

            # Stop once every possible syndrome is represented
            if len(lookup) == 2**r:
                return lookup

    return lookup