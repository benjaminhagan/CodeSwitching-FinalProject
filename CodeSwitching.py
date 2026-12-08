import numpy as np

from qiskit import QuantumRegister, AncillaRegister, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Pauli
#from LogicalQ.LogicalGeneral import LogicalCircuitGeneral as LC
from LogicalGeneral import LogicalCircuitGeneral as CodeGenerator
import Library as Lib
from MWDecoder import generate_quantum_lookup_table, generate_readout_lookup_table


class LogicalCircuit(QuantumCircuit):

    def __init__(self):
        #Sets up quantum circuit
        n, k, d = Lib.ten_one_two["label"]
        self.qreg = QuantumRegister(n, name='q')
        self.areg = AncillaRegister(n-k, name='a')
        self.creg = ClassicalRegister(n, name='c')
        super().__init__(self.qreg, self.areg, self.creg)
        
        #Gets encoding circuit, qubit labeling, generator matrix, and logical operators from CodeGenerator
        steane_code = CodeGenerator(1, **Lib.steane)
        self.steane_enc_gate = steane_code.encoding_gate
        self.steane_enc_gate.name = "steane_encode"
        self.steane_qubit_map = steane_code.qubit_map.tolist()
        self.steane_G = steane_code.G_non_standard[:, :, np.argsort(self.steane_qubit_map)]
        self.steane_XL = steane_code.LogicalXGate
        self.steane_XL.name = "steane_logical_X"
        self.steane_YL = steane_code.LogicalYGate
        self.steane_YL.definition.global_phase -= np.pi/2
        self.steane_YL.name = "steane_logical_Y"
        self.steane_ZL = steane_code.LogicalZGate
        self.steane_ZL.name = "steane_logical_Z"

        tot_code = CodeGenerator(1, **Lib.ten_one_two)
        self.tot_enc_gate = tot_code.encoding_gate
        self.tot_enc_gate.name = "tot_encode"
        self.tot_qubit_map = tot_code.qubit_map.tolist()
        self.tot_G = tot_code.G_non_standard[:, :, np.argsort(self.tot_qubit_map)]
        self.tot_XL = tot_code.LogicalXGate
        self.tot_XL.name = "tot_logical_X"
        self.tot_YL = tot_code.LogicalYGate
        self.tot_YL.name = "tot_logical_Y"
        self.tot_YL.definition.global_phase -= np.pi/2
        self.tot_ZL = tot_code.LogicalZGate
        self.tot_ZL.name = "tot_logical_Z"

        self.active_code = None

    def encode(self, code_name="steane", initial_state=0):
        encoding_gate = None
        qubit_map = None
        XL_gate = None

        if code_name == "tot" or code_name == "ten_one_two":
            self.active_code = "ten_one_two"
            encoding_gate, qubit_map, XL_gate = self.tot_enc_gate, self.tot_qubit_map, self.tot_XL
        elif code_name == "steane":
            self.active_code = "steane"
            encoding_gate, qubit_map, XL_gate = self.steane_enc_gate, self.steane_qubit_map, self.steane_XL
        else:
            raise ValueError("Not a valid code name")

        self.append(encoding_gate, qubit_map)
        self.barrier()
        if initial_state == 1:
            self.append(XL_gate, qubit_map)
            self.barrier()

    def add_error(self, error, code_for_syndrome=None):
        expected_syndrome = None
        G = None
        n = None

        #Assign proper G matrix and n_qubits
        if code_for_syndrome == "tot" or code_for_syndrome == "ten_one_two":
            G, n = self.tot_G, Lib.ten_one_two["label"][0]
        elif code_for_syndrome == "steane":
            G, n = self.steane_G, Lib.steane["label"][0]
        elif code_for_syndrome is not None:
            raise ValueError("Not a valid code name")

        #Apply corresponding error type and calculate expected syndrome if specified
        if error[0] == 'X':
            super().x(self.qreg[error[1]])
            if code_for_syndrome is not None:
                expected_syndrome = G[1] @ np.eye(n)[error[1]]
        if error[0] == 'Y':
            super().y(self.qreg[error[1]])
            if code_for_syndrome is not None:
                expected_syndrome = (G[0] @ np.eye(n)[error[1]] + G[1] @ np.eye(n)[error[1]]) % 2
        if error[0] == 'Z':
            super().z(self.qreg[error[1]])
            if code_for_syndrome is not None:
                expected_syndrome = G[0] @ np.eye(n)[error[1]]
        self.barrier()

        if code_for_syndrome is not None:
            expected_syndrome = expected_syndrome[::-1] #Reverse order for Qiskit's convention
            expected_syndrome = "".join(map(str, expected_syndrome.astype(int))) #Can comment out this line if you want it in array form instead of string

        return expected_syndrome

    # def logical_measure(self, basis="Z"):
    #     CXL_gate, CYL_gate, CZL_gate, qubit_map = None, None, None, None

    #     if self.active_code == "ten_one_two":
    #         CXL_gate, CYL_gate, CZL_gate = self.tot_XL.control(1), self.tot_YL.control(1), self.tot_ZL.control(1)
    #         qubit_map = self.tot_qubit_map
    #     elif self.active_code == "steane":
    #         CXL_gate, CYL_gate, CZL_gate = self.steane_XL.control(1), self.steane_YL.control(1), self.steane_ZL.control(1)
    #         qubit_map = self.steane_qubit_map

    #     super().h(self.areg[0])
    #     if basis == "Z":
    #         self.append(CZL_gate, [self.areg[0]] + qubit_map)
    #     if basis == "X":
    #         self.append(CXL_gate, [self.areg[0]] + qubit_map)
    #     if basis == "Y":
    #         self.append(CYL_gate, [self.areg[0]] + qubit_map)
    #     super().h(self.areg[0])

    #     self.measure(self.areg[0], self.creg[0])
    #     self.reset(self.areg[0])
    #     self.barrier()

    def logical_measure(self, basis="Z"):

        if basis == "X":
            super().h(self.qreg)
        elif basis == "Y":
            super().s(self.qreg)
            super().h(self.qreg)

        self.measure(self.qreg, self.creg)
        self.barrier()

    ##### Various stabilizer measurements

    def measure_stabilizers(self, stabilizers):
        for i, stab in enumerate(stabilizers):
            super().h(self.ancillas[i])
            for j, s in enumerate(stab):
                if s == 'X':
                    self.cx(self.ancillas[i], self.qubits[j])
                if s == 'Y':
                    self.cy(self.ancillas[i], self.qubits[j])
                if s == 'Z':
                    self.cz(self.ancillas[i], self.qubits[j])
            super().h(self.ancillas[i])
            self.barrier()
        self.measure(self.ancillas[:len(stabilizers)], self.clbits[:len(stabilizers)])
        self.reset(self.ancillas[:len(stabilizers)])
        self.barrier()

    def measure_steane_stabilizers(self):
        self.measure_stabilizers(Lib.steane["stabilizer_tableau"])

    def measure_steane_gauge(self):
        self.measure_stabilizers(Lib.steane_gauge_generators)

    def measure_steane_subsystem(self):
        self.measure_stabilizers(Lib.steane_subsystem_generators)

    def measure_tot_stabilizers(self):
        self.measure_stabilizers(Lib.ten_one_two["stabilizer_tableau"])

    def measure_tot_gauge(self):
        self.measure_stabilizers(Lib.tot_gauge_generators)

    def measure_tot_subsystem(self):
        self.measure_stabilizers(Lib.tot_subsystem_generators)


    ###### Code Switching Protocol

    def switch_steane_to_tot(self):
        if self.active_code != "steane":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "ten_one_two"

        self.reset(self.qreg[7:])
        super().h(self.qreg[7:])
        self.barrier()
        self.measure_tot_gauge()

        #Lists the support indices of each steane generator that anticommutes with the corresponding tot gauge generator
        #Serves as a simplified lookup table
        switching_ops = [
            [0,1,2,3],
            [1,2,4,5],
            [2,3,5,6],
        ]

        for bit, support in zip(self.clbits[:3], switching_ops):
            with self.if_test((bit, 1)):
                super().x(support)
        self.barrier()

    def switch_tot_to_steane(self):
        if self.active_code != "ten_one_two":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "steane"

        self.measure_steane_gauge()

        #Lists the support indices of each tot generator that anticommutes with the corresponding steane gauge generator
        #Serves as a simplified lookup table
        switching_ops = [
            [2,5,7],
            [2,3,8],
            [1,2,9],
        ]

        for bit, support in zip(self.clbits[:3], switching_ops):
            with self.if_test((bit, 1)):
                super().z(support)
        self.barrier()
        self.reset(self.qreg[7:])
        self.barrier()


    ##### Logical Gates

    def x(self):
        X_gate, qubit_map = None, None

        if self.active_code == "ten_one_two":
            X_gate, qubit_map = self.tot_XL, self.tot_qubit_map
        elif self.active_code == "steane":
            X_gate, qubit_map = self.steane_XL, self.steane_qubit_map

        self.append(X_gate, qubit_map)
        self.barrier()

    def y(self):
        Y_gate, qubit_map = None, None

        if self.active_code == "ten_one_two":
            Y_gate, qubit_map = self.tot_YL, self.tot_qubit_map
        elif self.active_code == "steane":
            Y_gate, qubit_map = self.steane_YL, self.steane_qubit_map

        self.append(Y_gate, qubit_map)
        self.barrier()

    def z(self):
        Z_gate, qubit_map = None, None

        if self.active_code == "ten_one_two":
            Z_gate, qubit_map = self.tot_ZL, self.tot_qubit_map
        elif self.active_code == "steane":
            Z_gate, qubit_map = self.steane_ZL, self.steane_qubit_map

        self.append(Z_gate, qubit_map)
        self.barrier()

    def h(self, stay_in_steane=True):
        if self.active_code == "ten_one_two":
            self.switch_tot_to_steane()
        
        super().h(self.qreg[:7])
        self.barrier()

        if not stay_in_steane:
            self.switch_steane_to_tot()

    def s(self):
        if self.active_code == "steane":
            super().sdg(self.qreg[:7])
        elif self.active_code == "ten_one_two":
            super().s(self.qreg[[0, 2, 4, 6]])
            super().sdg(self.qreg[[1, 3, 5]])

        self.barrier()

    def sdg(self):
        if self.active_code == "steane":
            super().s(self.qreg[:7])
        elif self.active_code == "ten_one_two":
            super().sdg(self.qreg[[0, 2, 4, 6]])
            super().s(self.qreg[[1, 3, 5]])
        
        self.barrier()

    def t(self, stay_in_tot=False):
        if self.active_code == "steane":
            self.switch_steane_to_tot()

        super().t(self.qreg[[0, 2, 4, 6]])
        super().tdg(self.qreg[[1, 3, 5]])
        super().ccz(self.qreg[7], self.qreg[8], self.qreg[9])

        self.barrier()
        if not stay_in_tot:
            self.switch_tot_to_steane()
            self.barrier()

    def tdg(self, stay_in_tot=False):
        if self.active_code == "steane":
            self.switch_steane_to_tot()

        super().tdg(self.qreg[[0, 2, 4, 6]])
        super().t(self.qreg[[1, 3, 5]])
        super().ccz(self.qreg[7], self.qreg[8], self.qreg[9])

        self.barrier()
        if not stay_in_tot:
            self.switch_tot_to_steane()
            self.barrier()

    def sqrt_x(self, stay_in_steane=True):
        self.h()
        self.s()
        self.h(stay_in_steane=stay_in_steane)

    def sqrt_y(self, stay_in_steane=True):
        if self.active_code == "ten_one_two":
            self.switch_tot_to_steane()
        self.z()
        self.h(stay_in_steane=stay_in_steane)



    def gate_sequence(self, gates):
        for gate in gates:
            gate = gate.lower()
            match gate:
                case 'x':
                    self.x()
                case 'x':
                    self.y()
                case 'z':
                    self.z()
                case 'h':
                    self.h()
                case 's':
                    self.s()
                case 'sdg':
                    self.sdg()
                case 't':
                    self.t()
                case 'tdg':
                    self.tdg()
                case 'sqrt_x':
                    self.sqrt_x()
                case 'sqrt_y':
                    self.sqrt_y()
                case _:
                    raise ValueError(f"({gate}) is not a supported operation")



    def get_logical_counts(self, counts: dict, decoding_type=None, measurement_basis='Z', max_weight_decoding=None):
        logical_counts = {'0': 0, '1': 0}

        #Decodes based on parity matrix and number of qubits in code
        def decode(n=7, H=None):
            if decoding_type == "correct":
                lookup_table = generate_readout_lookup_table(H, max_weight=max_weight_decoding)

            for bitstring in counts.keys():
                bit_array = np.array(list(bitstring[::-1]), dtype=int)[:n]
    
                if decoding_type is not None:
                    syndrome = H @ bit_array % 2
                    if decoding_type == "detect":
                        if np.any(syndrome):
                            continue
                    elif decoding_type == "correct":
                        error = lookup_table.get(tuple(syndrome))
                        if error is None:
                            continue
                        bit_array ^= error

                parity = np.sum(bit_array[:7]) % 2
                logical_counts[str(parity)] += counts[bitstring]

        #Selects args to pass to decoding function
        if decoding_type is None:
            decode()
        else:
            if self.active_code == "steane":
                H = self.steane_G[0][np.any(self.steane_G[0], axis=1)] #Same parity check matrix for every measurement basis
                decode(n=7, H=H)

            elif self.active_code == "ten_one_two":
                match measurement_basis:
                    case 'X':
                        H = self.tot_G[0][np.any(self.tot_G[0], axis=1)]
                    case 'Z':
                        H = self.tot_G[1][np.any(self.tot_G[1], axis=1)]
                    case 'Y':
                        H = np.zeros((0, 10), dtype=int) #No purely Y stabilizers

                decode(n=10, H=H)

        return logical_counts