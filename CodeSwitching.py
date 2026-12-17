import numpy as np

from qiskit import QuantumRegister, AncillaRegister, ClassicalRegister, QuantumCircuit
#from LogicalQ.LogicalGeneral import LogicalCircuitGeneral as LC
from LogicalGeneral import LogicalCircuitGeneral as CodeGenerator
import Library as Lib
from MWDecoder import generate_readout_lookup_table, decode_readout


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

    def cardinal_initialization(self, initial_state):
        #Rotates central physical qubit that the encoding encodes
        state_bit = 6 if self.active_code == "steane" else 7
        match initial_state:
            case '0':
                pass
            case '1':
                super().x(self.qreg[state_bit])
            case '+':
                super().h(self.qreg[state_bit])
            case '-':
                super().x(self.qreg[state_bit])
                super().h(self.qreg[state_bit])
            case '+i':
                super().h(self.qreg[state_bit])
                super().s(self.qreg[state_bit])
            case '-i':
                super().h(self.qreg[state_bit])
                super().sdg(self.qreg[state_bit])
            case _:
                raise ValueError("Not a valid initialization state")

    def encode(self, code_name="steane", initial_state='0'):
        if code_name == "tot" or code_name == "ten_one_two":
            self.active_code = "ten_one_two"
            encoding_gate, qubit_map, XL_gate = self.tot_enc_gate, self.tot_qubit_map, self.tot_XL
        elif code_name == "steane":
            self.active_code = "steane"
            encoding_gate, qubit_map, XL_gate = self.steane_enc_gate, self.steane_qubit_map, self.steane_XL
        else:
            raise ValueError("Not a valid code name")

        self.cardinal_initialization(initial_state)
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

    def logical_measure(self, basis="Z"):
        if basis not in ("X", "Y", "Z"):
            raise ValueError("Not a valid measurement basis")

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

    def _logical_pauli(self, pauli):
        if self.active_code == "ten_one_two":
            gate, qubit_map = getattr(self, f"tot_{pauli}L"), self.tot_qubit_map
        elif self.active_code == "steane":
            gate, qubit_map = getattr(self, f"steane_{pauli}L"), self.steane_qubit_map
        else:
            raise ValueError("No active code: call encode() first")

        self.append(gate, qubit_map)
        self.barrier()

    def x(self):
        self._logical_pauli("X")

    def y(self):
        self._logical_pauli("Y")

    def z(self):
        self._logical_pauli("Z")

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
                case 'y':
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



    def readout_checks(self, measurement_basis='Z'):
        """
        Parity checks H and logical vector of a logical_measure readout of the active code.

        H has one row per stabilizer that can be computed from the measured bits. logical marks the
        measured bits whose parity is the logical outcome. Both are indexed with qubit 0 first.
        """
        if measurement_basis not in ('X', 'Y', 'Z'):
            raise ValueError("Not a valid measurement basis")

        if self.active_code == "steane":
            n, G = 7, self.steane_G[0] #Same parity check matrix for every measurement basis
        elif self.active_code == "ten_one_two":
            #No purely Y stabilizers, so a Y measurement has no checks
            n, G = 10, {'X': self.tot_G[0], 'Z': self.tot_G[1], 'Y': np.zeros((0, 10))}[measurement_basis]
        else:
            raise ValueError("No active code: call encode() first")

        H = G[np.any(G, axis=1)].astype(np.uint8)
        logical = (np.arange(n) < 7).astype(np.uint8) #Both codes have logical X, Y and Z operators acting on qubits 0-6
        return H, logical

    def get_logical_counts(self, counts: dict, decoding_type=None, measurement_basis='Z', max_weight_decoding=None, discard_ambiguous=True):
        """
        Logical counts of a logical_measure readout.

        decoding_type: None (parity as measured), "detect" (discard shots with a violated parity check)
        or "correct" (minimum-weight correction of the measured bits, up to max_weight_decoding flips).
        discard_ambiguous: with "correct", discard shots whose syndrome has equally light corrections
        that disagree on the logical outcome. If False, the first correction found is applied.
        """
        if decoding_type is None:
            #No checks needed: parity of the first 7 qubits as measured
            H, logical = np.zeros((0, 10), dtype=np.uint8), (np.arange(10) < 7).astype(np.uint8)
        else:
            H, logical = self.readout_checks(measurement_basis)

        lookup_table = None
        if decoding_type == "correct":
            lookup_table = generate_readout_lookup_table(H, max_weight=max_weight_decoding, logical=logical if discard_ambiguous else None)

        logical_counts = {'0': 0, '1': 0}
        for bitstring, count in counts.items():
            bits = np.array(list(bitstring[::-1]), dtype=np.uint8)[:len(logical)]
            outcome = decode_readout(bits, H, logical, decoding_type, lookup_table)
            if outcome is not None:
                logical_counts[str(outcome)] += count

        return logical_counts
