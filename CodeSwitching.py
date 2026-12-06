import numpy as np

from qiskit import QuantumRegister, AncillaRegister, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Pauli

steane_code = {
    "label": (7,1,3),
    "stabilizer_tableau": [
      "XXXXIII",
      "IXXIXXI",
      "IIXXIXX",
      "ZZZZIII",
      "IZZIZZI",
      "IIZZIZZ",
    ]
}

class LogicalCircuit():

    def init(self, n_logical_qubits):
        self.generate_code(steane_code)
