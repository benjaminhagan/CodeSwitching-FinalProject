import numpy as np

from qiskit import QuantumRegister, AncillaRegister, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Pauli
from qiskit.circuit.classical import expr
#from LogicalQ.LogicalGeneral import LogicalCircuitGeneral as LC
from LogicalGeneral import LogicalCircuitGeneral as CodeGenerator
import Library as Lib
from MWDecoder import generate_quantum_lookup_table, generate_readout_lookup_table


class LogicalCircuitFT(QuantumCircuit):

    def __init__(self):
        #Sets up quantum circuit
        n, k, d = Lib.ten_one_two["label"]
        self.qreg = QuantumRegister(n, name='q')
        self.areg = AncillaRegister(6, name='a')
        self.enc_verify_creg = ClassicalRegister(1, name='c_ev')
        self.detect_creg = ClassicalRegister(9, name='c_det')
        self.flag_creg = ClassicalRegister(3, name='c_flag')
        self.t_check_creg = ClassicalRegister(2, name='c_t')
        self.log_meas_creg = ClassicalRegister(n, name='c_lm')
        super().__init__(self.qreg, self.areg, self.enc_verify_creg, self.detect_creg,
                         self.flag_creg, self.t_check_creg, self.log_meas_creg)
        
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
        self.initial_state = None
        self.use_t_check = False

    def cardinal_initialization(self, initial_state, verification=True):
        #Rotates central physical qubit that the encoding encodes
        state_bit = 6 if self.active_code == "steane" else 7
        match initial_state:
            case '0':
                if verification:
                    self.initial_state = '0'
            case '1':
                super().x(self.qreg[state_bit])
                if verification:
                    self.initial_state = '1'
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
            

    def encode(self, code_name="steane", initial_state='0', verification=True):
        encoding_gate = None
        qubit_map = None

        if code_name == "tot" or code_name == "ten_one_two":
            self.active_code = "ten_one_two"
            encoding_gate, qubit_map, XL_gate = self.tot_enc_gate, self.tot_qubit_map, self.tot_XL
        elif code_name == "steane":
            self.active_code = "steane"
            encoding_gate, qubit_map, XL_gate = self.steane_enc_gate, self.steane_qubit_map, self.steane_XL
        else:
            raise ValueError("Not a valid code name")

        self.cardinal_initialization(initial_state, verification=verification)
        self.append(encoding_gate, qubit_map)
        self.barrier()
        if initial_state == 1:
            self.append(XL_gate, qubit_map)
            self.barrier()

        if verification and (initial_state=='0' or initial_state=='1'):
            verif_idx = [0, 2, 5] if code_name=="steane" else [0, 1, 5, 9]
            self.cx(self.qreg[verif_idx], self.areg[0])
            self.measure(self.areg[0], self.enc_verify_creg)
            self.reset(self.areg[0])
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

        if basis == "X":
            super().h(self.qreg)
        elif basis == "Y":
            super().s(self.qreg)
            super().h(self.qreg)

        self.measure(self.qreg, self.log_meas_creg)
        self.barrier()

    ##### Various stabilizer measurements

    def measure_stabilizers(self, stabilizers, flag=False, round=1, meas_cbits=None):
        for i, stab in enumerate(stabilizers):
            counter = 0 #Tracks where to put flag qubit interactions

            super().h(self.ancillas[i])
            for j, s in enumerate(stab):
                counter += 1
                if s == 'X':
                    self.cx(self.ancillas[i], self.qubits[j])
                    if (counter==1 or counter==3) and flag:
                        self.cx(self.ancillas[i], self.ancillas[i+len(stabilizers)])
                elif s == 'Y':
                    self.cy(self.ancillas[i], self.qubits[j])
                elif s == 'Z':
                    self.cz(self.ancillas[i], self.qubits[j])
                else:
                    counter -= 1
            super().h(self.ancillas[i])
            self.barrier()

        #Measures bulk qubits in X basis and measures flag qubits
        if flag:
            super().h(self.qreg[7:])
            self.barrier()
            self.measure(self.ancillas[len(stabilizers):], self.flag_creg)
            self.measure(self.qreg[7:], self.detect_creg[3:6])
            self.reset(self.qreg[7:])
            
        #Measures onto different classical bits since steane -> ten qubit code switch requires multiple rounds
        cbits = self.detect_creg[(round-1)*len(stabilizers):round*len(stabilizers)] if meas_cbits is None else meas_cbits
        self.measure(self.ancillas[:len(stabilizers)], cbits)
        self.reset(self.ancillas)
        self.barrier()

    def measure_steane_stabilizers(self):
        self.measure_stabilizers(Lib.steane["stabilizer_tableau"])

    def measure_steane_gauge(self, flag=True):
        self.measure_stabilizers(Lib.steane_gauge_generators, flag=flag)

    def measure_steane_subsystem(self):
        self.measure_stabilizers(Lib.steane_subsystem_generators)

    def measure_tot_stabilizers(self):
        self.measure_stabilizers(Lib.ten_one_two["stabilizer_tableau"])

    def measure_tot_gauge(self, round=1):
        self.measure_stabilizers(Lib.tot_gauge_generators, round=round)

    def measure_tot_subsystem(self):
        self.measure_stabilizers(Lib.tot_subsystem_generators)


    ###### Code Switching Protocol

    def switch_steane_to_tot(self):
        if self.active_code != "steane":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "ten_one_two"

        #Lists the support indices of each steane generator that anticommutes with the corresponding tot gauge generator
        #Serves as a simplified lookup table
        switching_ops = [
            [0,1,2,3],
            [1,2,4,5],
            [2,3,5,6],
        ]

        def switch_gates(clbits):
            for bit, support in zip(clbits, switching_ops):
                with self.if_test((bit, 1)):
                    super(LogicalCircuitFT, self).x(support)
            self.barrier()

        #Prepare auxiliary qubits
        self.reset(self.qreg[7:])
        super().h(self.qreg[7:])
        self.barrier()

        #Two rounds of gauge stabilizer measurements
        self.measure_stabilizers(Lib.tot_gauge_generators + Lib.tot_gauge_generators)

        #Checks agreement between the two rounds
        s1 = self.detect_creg[:3]
        s2 = self.detect_creg[3:6]
        agree = expr.equal(s1[0], s2[0])

        for i in range(1, 3):
            agree = expr.logic_and(agree,expr.equal(s1[i], s2[i]))

        auxiliary_cbits = self.flag_creg[0:2]
        with self.if_test(agree) as else_:
            self.measure_stabilizers(Lib.tot_subsystem_generators[4:], meas_cbits=auxiliary_cbits)
            switch_gates(self.detect_creg[3:6])
        with else_:
            stabs = Lib.tot_gauge_generators + Lib.tot_subsystem_generators[4:6]
            meas_cbits = self.detect_creg[6:] + auxiliary_cbits
            self.measure_stabilizers(stabs, meas_cbits=meas_cbits)
            switch_gates(self.detect_creg[6:])

    #Need to use this method on QPU since it can't handle nested conditionals
    def switch_steane_to_tot_ibm(self):
        if self.active_code != "steane":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "ten_one_two"

        switching_ops = [
            [0, 1, 2, 3],
            [1, 2, 4, 5],
            [2, 3, 5, 6],
        ]

        #Prepare auxiliary qubits
        self.reset(self.qreg[7:])
        super().h(self.qreg[7:])
        self.barrier()

        # First two rounds of gauge measurements
        self.measure_stabilizers(Lib.tot_gauge_generators + Lib.tot_gauge_generators)

        s1 = self.detect_creg[:3]
        s2 = self.detect_creg[3:6]
        s3 = self.detect_creg[6:9]

        # Third round and subsystem checks (unconditional)
        auxiliary_cbits = self.flag_creg[:2]
        stabs = Lib.tot_gauge_generators + Lib.tot_subsystem_generators[4:6]
        self.measure_stabilizers(stabs, meas_cbits=s3 + auxiliary_cbits)

        # Check agreement between first two rounds
        agree = expr.equal(s1[0], s2[0])
        for i in range(1, 3):
            agree = expr.logic_and(agree, expr.equal(s1[i], s2[i]))

        # Flattened conditional corrections
        for i, support in enumerate(switching_ops):
            use_s2 = expr.logic_and(agree, expr.equal(s2[i], True))
            use_s3 = expr.logic_and(expr.logic_not(agree), expr.equal(s3[i], True))
            condition = expr.logic_or(use_s2, use_s3)

            with self.if_test(condition):
                super().x(support)

        self.barrier()


    def switch_tot_to_steane(self):
        if self.active_code != "ten_one_two":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "steane"

        self.measure_steane_gauge()
        self.barrier()

        #Lists the support indices of each tot generator that anticommutes with the corresponding steane gauge generator
        #Serves as a simplified lookup table
        switching_ops = [
            [2,5],
            [2,3],
            [1,2],
        ]

        for bit, support in zip(self.detect_creg[:3], switching_ops):
            with self.if_test((bit, 1)):
                super().z(support)
        self.barrier()

    def pre_T_check(self):
        checks = ['ZIIZIIIIIZ', 'IIIIIZZIZI']
        self.measure_stabilizers(checks, meas_cbits=self.t_check_creg)
        self.use_t_check = True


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

    def t(self, stay_in_tot=True):
        if self.active_code == "steane":
            self.switch_steane_to_tot()

        super().t(self.qreg[[0, 2, 4, 6]])
        super().tdg(self.qreg[[1, 3, 5]])
        super().ccz(self.qreg[7], self.qreg[8], self.qreg[9])

        self.barrier()
        if not stay_in_tot:
            self.switch_tot_to_steane()
            self.barrier()

    def tdg(self, stay_in_tot=True):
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



    def get_logical_counts(self, counts: dict, decoding_type=None, measurement_basis='Z', 
                           max_weight_decoding=None, totsteane_ps=False, steanetot_ps=False):

        counts = counts.copy()

        #FT post-selection tests
        for key in list(counts.keys()):
            lm, t_check, flag, det, ev = key.split()

            if self.use_t_check and '1' in t_check:
                counts.pop(key)
                continue

            if self.initial_state is not None and ev != self.initial_state:
                counts.pop(key)
                continue

            if totsteane_ps:
                if '1' in flag or det[3:6] != det[6:9]:
                    counts.pop(key)
                    continue

            if steanetot_ps:
                if '1' in flag:
                    counts.pop(key)
                    continue
        
        logical_counts = {'0': 0, '1': 0}

        #Decodes based on parity matrix and number of qubits in code
        def decode(n=7, H=None):
            if decoding_type == "correct":
                lookup_table = generate_readout_lookup_table(H, max_weight=max_weight_decoding)

            for bitstring in counts.keys():
                bit_array = np.array(list(bitstring[:10][::-1]), dtype=int)[:n]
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

class LogicalCircuitFTRevised(LogicalCircuitFT):
    """
    Alternative fault-tolerant code switching: LogicalCircuitFT (left unchanged above) with two fixes to the
    Steane -> [[10,1,2]] switch. See CS_FT_SWITCH_FIX.md for the bugs, the proofs and the single-fault analysis.

    Fix 1: qubits 7-9 are put in |+> at the start of the switch. The [[10,1,2]] X stabilizers (e.g. XXXXIIIXII) act
           on them, so without this the switched state is not a [[10,1,2]] codeword and the X checks of the flagged
           switch back (get_logical_counts(totsteane_ps=True)) read at random.
    Fix 2: the two auxiliary checks of the switch (the Steane Z stabilizers IZZIZZI, IIZZIZZ) are measured into a
           new register c_aux instead of c_flag[0:2], where switch_tot_to_steane overwrites them. They catch an X
           fault on a data qubit during the gauge rounds, which transversal T would turn into a logical S error.

    Everything else (registers, encoding, gates, routing of t() to the nested switch_steane_to_tot) is inherited.
    Count strings have one more field: "c_aux c_lm c_t c_flag c_det c_ev"; get_logical_counts rejects shots with a
    nonzero c_aux under totsteane_ps or steanetot_ps and otherwise behaves as LogicalCircuitFT.get_logical_counts.
    """

    def __init__(self):
        super().__init__()
        self.aux_creg = ClassicalRegister(2, name='c_aux')
        self.add_register(self.aux_creg)

    def _prepare_tot_qubits(self):
        #Fix 1: qubits 7-9 are |0> here (fresh, or reset by the flagged switch_tot_to_steane)
        QuantumCircuit.h(self, self.qreg[7:])
        self.barrier()

    def switch_steane_to_tot(self):
        if self.active_code != "steane":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "ten_one_two"
        self._prepare_tot_qubits()

        switching_ops = [
            [0,1,2,3],
            [1,2,4,5],
            [2,3,5,6],
        ]

        def switch_gates(clbits):
            for bit, support in zip(clbits, switching_ops):
                with self.if_test((bit, 1)):
                    QuantumCircuit.x(self, support)
            self.barrier()

        #Two rounds of gauge stabilizer measurements
        self.measure_stabilizers(Lib.tot_gauge_generators + Lib.tot_gauge_generators)

        #Checks agreement between the two rounds
        s1 = self.detect_creg[:3]
        s2 = self.detect_creg[3:6]
        agree = expr.equal(s1[0], s2[0])

        for i in range(1, 3):
            agree = expr.logic_and(agree,expr.equal(s1[i], s2[i]))

        auxiliary_cbits = self.aux_creg[:]  #Fix 2
        with self.if_test(agree) as else_:
            self.measure_stabilizers(Lib.tot_subsystem_generators[4:], meas_cbits=auxiliary_cbits)
            switch_gates(self.detect_creg[3:6])
        with else_:
            stabs = Lib.tot_gauge_generators + Lib.tot_subsystem_generators[4:6]
            meas_cbits = self.detect_creg[6:] + auxiliary_cbits
            self.measure_stabilizers(stabs, meas_cbits=meas_cbits)
            switch_gates(self.detect_creg[6:])

    def switch_steane_to_tot_ibm(self):
        if self.active_code != "steane":
            raise ValueError("Currently in wrong active code for this operation")
        self.active_code = "ten_one_two"
        self._prepare_tot_qubits()

        switching_ops = [
            [0, 1, 2, 3],
            [1, 2, 4, 5],
            [2, 3, 5, 6],
        ]

        # First two rounds of gauge measurements
        self.measure_stabilizers(Lib.tot_gauge_generators + Lib.tot_gauge_generators)

        s1 = self.detect_creg[:3]
        s2 = self.detect_creg[3:6]
        s3 = self.detect_creg[6:9]

        # Third round and subsystem checks (unconditional)
        auxiliary_cbits = self.aux_creg[:]  #Fix 2
        stabs = Lib.tot_gauge_generators + Lib.tot_subsystem_generators[4:6]
        self.measure_stabilizers(stabs, meas_cbits=s3 + auxiliary_cbits)

        # Check agreement between first two rounds
        agree = expr.equal(s1[0], s2[0])
        for i in range(1, 3):
            agree = expr.logic_and(agree, expr.equal(s1[i], s2[i]))

        # Flattened conditional corrections
        for i, support in enumerate(switching_ops):
            use_s2 = expr.logic_and(agree, expr.equal(s2[i], True))
            use_s3 = expr.logic_and(expr.logic_not(agree), expr.equal(s3[i], True))
            condition = expr.logic_or(use_s2, use_s3)

            with self.if_test(condition):
                QuantumCircuit.x(self, support)

        self.barrier()

    def get_logical_counts(self, counts: dict, decoding_type=None, measurement_basis='Z',
                           max_weight_decoding=None, totsteane_ps=False, steanetot_ps=False):
        #Removes the c_aux field (first in the key: last register added), rejecting on it under either post-selection
        stripped = {}
        for key, n in counts.items():
            aux, rest = key.split(' ', 1)
            if (totsteane_ps or steanetot_ps) and '1' in aux:
                continue
            stripped[rest] = stripped.get(rest, 0) + n
        return super().get_logical_counts(stripped, decoding_type=decoding_type, measurement_basis=measurement_basis,
                                          max_weight_decoding=max_weight_decoding, totsteane_ps=totsteane_ps,
                                          steanetot_ps=steanetot_ps)
