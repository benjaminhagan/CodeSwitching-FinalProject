import numpy as np

from qiskit import QuantumRegister, AncillaRegister, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Pauli
#from LogicalQ.LogicalGeneral import LogicalCircuitGeneral as LC
from LogicalGeneral import LogicalCircuitGeneral as CodeGenerator
import Library as Lib



class LogicalCircuit(QuantumCircuit):

    def init(self):
        n, k, d = Lib.ten_one_two["label"]
        
        #Gets encoding and circuit and qubit labeling map from LC
        steane_code = CodeGenerator(1, **steane_code)
        steane_enc_gate = tot_code.encoding_gate
        steane_qubit_map = tot_code.qubit_map.tolist()

        tot_code = CodeGenerator(1, **Lib.ten_one_two)
        tot_enc_gate = tot_code.encoding_gate
        tot_qubit_map = tot_code.qubit_map.tolist()

        
    
        #Sets up and encodes quantum circuit
        qreg, areg, creg = QuantumRegister(n, name='q'), AncillaRegister(n-k, name='a'), ClassicalRegister(n-k, name='c')
        qc = QuantumCircuit(qreg, areg, creg)
