import os
import re
from math import cos, pi, sin

import numpy as np
import qiskit
import qiskit.qasm2
import qiskit.qasm3
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit.library.standard_gates import RXGate, RYGate, RZGate, XGate
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DenseMatrix, Identity, X, Y, Z
from qulacs.state import inner_product


class AQCE:

    def __init__(self, N_QUBITS=4):
        self.N_QUBITS = N_QUBITS
        self.Pauli_matrix = [
            np.array([[1, 0], [0, 1]], dtype=complex),
            np.array([[0, 1], [1, 0]], dtype=complex),
            np.array(
                [
                    [0, -1j],
                    [1j, 0],
                ],
                dtype=complex,
            ),
            np.array([[1, 0], [0, -1]], dtype=complex),
        ]
        self.Pauli_matrix_product = [
            [np.kron(self.Pauli_matrix[i], self.Pauli_matrix[j]) for j in range(4)] for i in range(4)
        ]
        self.default_params = {
            "name": "f95",
            "M_0": 1,
            "M_delta": 1,
            "M_max": 3,
            "N": 2,
        }

    def update_nqb(self, n_feats):
        n = 1
        while(np.pow(2,n)<n_feats):
            n += 1
        self.N_QUBITS = n

    def qulacs_gates_to_qiskit(self, circ_qulacs):
        def normalize(arr, axis=0):
            norm = np.linalg.norm(arr, axis=axis)
            return arr / norm
        nqubits = circ_qulacs.get_qubit_count()
        qiskit_circuit = qiskit.QuantumCircuit(nqubits)
        #n = cirq.LineQubit.range(nqubits)
        for i in range (circ_qulacs.get_gate_count()):
            gate = circ_qulacs.get_gate(i)
            gate_type = gate.get_name()
            control = gate.get_control_index_list()
            target = gate.get_target_index_list()
            ###convert indices into the cirq ones###
            # control = [(nqubits - 1) - i for i in control]
            # control.reverse()
            # target = [(nqubits - 1) - i for i in target]
            # target.reverse()
            if gate_type == 'X':
                #qiskit_circuit.append(XGate, control + target, [])
                qiskit_circuit.append(XGate(), control + target, [])
            elif gate_type == 'X-rotation':
                #angle = gate.get_angle() * -1
                angle = gate.get_angle()
                qiskit_circuit.append(RXGate(angle), control + target, [])
            elif gate_type == 'Y-rotation':
                #angle = gate.get_angle() * -1
                angle = gate.get_angle()
                qiskit_circuit.append(RYGate(angle), control + target, [])
            elif gate_type == 'Z-rotation':
                #angle = gate.get_angle() * -1
                angle = gate.get_angle()
                qiskit_circuit.append(RZGate(angle), control + target, [])
            elif gate_type == 'DenseMatrix' or gate_type == 'Pauli-rotation':
                # ユニタリー近似
                mat = gate.get_matrix()
                X, _, Y = np.linalg.svd(mat, full_matrices=True)
                I = np.identity(len(mat))
                V = X @ I @ Y
                V = normalize(V)
                qiskit_circuit.append(UnitaryGate(V), control + target, [])
            else:
                print('--------Invalid Gate--------')
                print(gate_type)
                print('----------------------------')
        return qiskit_circuit

    def evaluate_F(self, target_state, Phi_state, Psi_state, idx):
        n_qubits = target_state.get_qubit_count()
        i = idx[0]
        j = idx[1]

        Pauli_i = [Identity(i), X(i), Y(i), Z(i)]
        Pauli_j = [Identity(j), X(j), Y(j), Z(j)]
        Pauli_Psi_state = QuantumState(n_qubits)

        F = np.zeros((4, 4), dtype=complex)
        for k in range(4):
            for l in range(4):
                Pauli_Psi_state.load(Psi_state)
                Pauli_i[k].update_quantum_state(Pauli_Psi_state)
                Pauli_j[l].update_quantum_state(Pauli_Psi_state)
                f_kl = inner_product(Phi_state, Pauli_Psi_state) / 4
                F += f_kl * self.Pauli_matrix_product[k][l]

        return F

    def evaluate_Rho(self, target_state, Psi_state, idx):
        n_qubits = target_state.get_qubit_count()
        i = idx[0]
        j = idx[1]

        Pauli_i = [Identity(i), X(i), Y(i), Z(i)]
        Pauli_j = [Identity(j), X(j), Y(j), Z(j)]
        Pauli_Psi_state = QuantumState(n_qubits)

        Rho = np.zeros((4, 4), dtype=complex)
        for k in range(4):
            for l in range(4):
                Pauli_Psi_state.load(Psi_state)
                Pauli_i[k].update_quantum_state(Pauli_Psi_state)
                Pauli_j[l].update_quantum_state(Pauli_Psi_state)
                rho_kl = inner_product(Psi_state, Pauli_Psi_state) / 4
                Rho += rho_kl * self.Pauli_matrix_product[k][l]

        return Rho

    def AQCE_python(self, target_state, M_0, M_delta, M_max, N):
        n_qubits = target_state.get_qubit_count()
        I_gate = DenseMatrix(0, [[1, 0], [0, 1]])
        C = [I_gate for i in range(M_0)]
        C_inv = [I_gate for i in range(M_0)]
        M = M_0
        Psi_state = QuantumState(n_qubits)
        Phi_state = QuantumState(n_qubits)

        while M < M_max:
            for add_couont in range(M_delta):
                max = -1
                idx = (-1, -1)

                Psi_state.load(target_state)
                for k in reversed(range(M)):
                    C_inv[k].update_quantum_state(Psi_state)

                for i in range(n_qubits):
                    for j in range(i + 1, n_qubits):
                        Rho = self.evaluate_Rho(target_state, Psi_state, (i, j))
                        eigenvalue = np.linalg.eigvalsh(Rho)
                        if eigenvalue[-1] > max:
                            max = eigenvalue[-1]
                            idx = (i, j)
                            max_Rho = Rho

                eigenvalue, eigenvec = np.linalg.eigh(max_Rho)
                V = np.fliplr(eigenvec)
                C.insert(0, DenseMatrix([idx[1], idx[0]], V))
                C_inv.insert(0, DenseMatrix([idx[1], idx[0]], np.conjugate(V.T)))
                M += 1

            for sweep_count in range(N):
                for m in range(M):
                    max = -1
                    idx = (-1, -1)

                    Phi_state.set_zero_state()
                    for k in range(m):
                        C[k].update_quantum_state(Phi_state)

                    Psi_state.load(target_state)
                    for k in reversed(range(m + 1, M)):
                        C_inv[k].update_quantum_state(Psi_state)

                    for i in range(n_qubits):
                        for j in range(i + 1, n_qubits):
                            F = self.evaluate_F(target_state, Phi_state, Psi_state, (i, j))
                            D = np.linalg.svd(F, compute_uv=False)
                            if sum(D) > max:
                                max = sum(D)
                                idx = (i, j)
                                max_F = F

                    X, D, Y = np.linalg.svd(max_F, full_matrices=True)
                    U = X @ Y
                    C[m] = DenseMatrix([idx[1], idx[0]], U)
                    C_inv[m] = DenseMatrix([idx[1], idx[0]], np.conjugate(U.T))

        return C

    def expand_qasm_macros(self, src_qasm):
        pi_mul_pattern = re.compile(r'pi\*([+-]?\d+(?:\.\d*)?|.\d+)')
        pi_div_pattern = re.compile(r'pi/([+-]?\d+(?:\.\d*)?|.\d+)')
        mul_pattern_minus = re.compile(r'-\d\*([+-]?\d+(?:\.\d*)?|.\d+)')
        div_pattern_minus = re.compile(r'-\d/([+-]?\d+(?:\.\d*)?|.\d+)')
        mul_pattern = re.compile(r'\d\*([+-]?\d+(?:\.\d*)?|.\d+)')
        div_pattern = re.compile(r'\d/([+-]?\d+(?:\.\d*)?|.\d+)')
        lines = src_qasm.splitlines()
        macros = {}
        res_qasm = ''
        for line in lines:
            if line == "":
                continue
            line = pi_mul_pattern.sub(lambda match : str(np.pi*float(match.group(1))), line)
            line = pi_div_pattern.sub(lambda match : str(np.pi/float(match.group(1))), line)
            line = mul_pattern_minus.sub(lambda match : str(eval(match.group(0))), line)
            line = div_pattern_minus.sub(lambda match : str(eval(match.group(0))), line)
            line = mul_pattern.sub(lambda match : str(eval(match.group(0))), line)
            line = div_pattern.sub(lambda match : str(eval(match.group(0))), line)
            #print("line:",line)
            line = line.replace('pi', str(np.pi))
            words = line.split()
            name = words[0]
            if name == 'gate':
                key = words[1]
                args = words[2].split(',')
                gates = list(map(lambda g:g + ';' , ' '.join(words[4:-1]).split(';')[:-1]))
                macros[key] = (args, gates)
            elif name in macros:
                img_args = words[1][:-1].split(',')
                data = macros[name]
                for gate in data[1]:
                    res_line = gate.strip()
                    for i in range(len(img_args)):
                        res_line = res_line.replace(data[0][i], img_args[i])
                    res_qasm += res_line + '\n'
            else:
                res_qasm += line + '\n'
        return res_qasm

    def convert(self, circ_qulacs):
        n_qubit = circ_qulacs.get_qubit_count()
        standard_circ_qiskit = self.qulacs_gates_to_qiskit(circ_qulacs)
        #print(standard_circ_qiskit)
        #standard_circ_qasm = standard_circ_qiskit.qasm()
        standard_circ_qasm = qiskit.qasm2.dumps(standard_circ_qiskit)
        qasm = self.expand_qasm_macros(standard_circ_qasm)
        #final_qasm = convert_v2_to_v3(qasm)
        final_qasm = qasm
        final_qasm += f"creg c[{n_qubit}];"
        for q in range(self.N_QUBITS):
            final_qasm += f'measure q[{q}] -> c[{q}];'
        #measure q -> c;
        return final_qasm

    def convert_to_quantum_state(self, data):
        state = QuantumState(self.N_QUBITS)
        #print(f'state = {state}')
        add_size = 2 ** self.N_QUBITS - len(data)
        #print(f'add_size = {add_size}')
        for _ in range(add_size):
            data = np.append(data, 0)

        state.load(data)
        #print(f'state = {state}')
        squared_norm = max(state.get_squared_norm(), np.finfo(float).tiny)
        state.normalize(squared_norm)
        #print(f'state = {state}')
        return state

    def create_qasm(self, data, params):
        #global target_state
        #print(f'params = {params}')
        #print(f'(create_qasm) raw input data = {data}')
        state = self.convert_to_quantum_state(data)
        #print('target')
        #print(state)
        p = params
        gates = self.AQCE_python(state, p["M_0"], p["M_delta"], p["M_max"], p["N"])
        circuit = QuantumCircuit(self.N_QUBITS)
        for g in gates:
            circuit.add_gate(g)

        #circuit_drawer(circuit)
        #qasm = convert_qulacs_circuit_to_QASM(circuit)
        qasm = self.convert(circuit)
        target_state = QuantumState(self.N_QUBITS)
        circuit.update_quantum_state(target_state)
        fidelity = inner_product(state, target_state)
        #print("fidelity:", fidelity)
        #show_state_figure(target_state)
        #decode_state(target_state)
        #print(f'target state = {target_state}')
        return qasm, target_state.get_vector(), circuit, fidelity

    def reorder_linear(self, data):
        return data.flatten().tolist()

    def reorder_hierarchical(self, data, blocksize=2):
        if data.shape[0]==data.shape[1]==1:
            return [data[0][0].item()]
        else:
            res = []
            splitsize = int(data.shape[0]/blocksize)
            for i in range(blocksize):
                for j in range(blocksize):
                    block = data[i*splitsize:(i+1)*splitsize,j*splitsize:(j+1)*splitsize]
                    res += self.reorder_hierarchical(block, blocksize=blocksize)
            return res

    def reorder_hierarchical_3d(self, data, blocksize=2):
        if data.shape[0]==data.shape[1]==data.shape[2]==1:
            return [data[0][0][0].item()]
        else:
            res = []
            splitsize = int(data.shape[0]/blocksize)
            for i in range(blocksize):
                for j in range(blocksize):
                    for k in range(blocksize):
                        block = data[i*splitsize:(i+1)*splitsize,j*splitsize:(j+1)*splitsize,k*splitsize:(k+1)*splitsize]
                        res += self.reorder_hierarchical_3d(block, blocksize=blocksize)
            return res

    def _spatial_reorder(self, dim, reordering):
        if reordering == 'linear':
            return self.reorder_linear
        if reordering != 'hierarchical':
            raise ValueError("reordering must be 'hierarchical' or 'linear'")
        if dim == '2d':
            return self.reorder_hierarchical
        if dim == '3d':
            return self.reorder_hierarchical_3d
        raise ValueError("dim must be '2d' or '3d'")

    def to_FRQI_state(self, img_data, dim='2d', *, reordering='hierarchical'):
        data_reord = self._spatial_reorder(dim, reordering)(img_data)
        state = [0. for _ in range(len(data_reord)*2)]
        for i, val in enumerate(data_reord):
            c = cos(val*pi/2)
            s = sin(val*pi/2)
            state[i] = c
            state[i+len(data_reord)] = s
        return state

    def to_grayscale_state(self, img_data, dim='2d', *, reordering='hierarchical'):
        return self._spatial_reorder(dim, reordering)(img_data)

    def to_MCRQI_state(self, img_data, dim='2d', *, reordering='hierarchical'):
        reorder = self._spatial_reorder(dim, reordering)
        data_r, data_g, data_b = (reorder(img_data[channel]) for channel in range(3))
        chunk_size = len(data_r)
        state = [0. for _ in range(chunk_size*8)]
        for i, val in enumerate(data_r):
            c = cos(val*pi/2)
            s = sin(val*pi/2)
            state[i+0*chunk_size] = c
            state[i+4*chunk_size] = s
        for i, val in enumerate(data_g):
            c = cos(val*pi/2)
            s = sin(val*pi/2)
            state[i+1*chunk_size] = c
            state[i+5*chunk_size] = s
        for i, val in enumerate(data_b):
            c = cos(val*pi/2)
            s = sin(val*pi/2)
            state[i+2*chunk_size] = c
            state[i+6*chunk_size] = s
        return state

    def to_color_state(self, img_data, dim='2d', *, reordering='hierarchical'):
        reorder = self._spatial_reorder(dim, reordering)
        data_r, data_g, data_b = (reorder(img_data[channel]) for channel in range(3))
        chunk_size = len(data_r)
        state = [0. for _ in range(chunk_size*4)]
        for i, val in enumerate(data_r):
            state[i+0*chunk_size] = val
        for i, val in enumerate(data_g):
            state[i+1*chunk_size] = val
        for i, val in enumerate(data_b):
            state[i+2*chunk_size] = val
        return state

    def reshape_data_v2(self, data, encoding='amplitude', *, reordering='hierarchical'):
        """Encode batched grayscale or RGB data using the selected encoding family."""
        if encoding not in ('amplitude', 'frqi'):
            raise ValueError("encoding must be 'amplitude' or 'frqi'")
        ndims = len(data.shape)
        if ndims==2:
            # 1D data with n samples and d features
            return data
        elif ndims==3:
            # grayscale image data; should have channel as second dimension
            s = data.shape
            data = np.reshape(data, [s[0],1,s[1],s[2]])
            return self.reshape_data_v2(data, encoding=encoding, reordering=reordering)
        elif ndims in (4, 5):
            dim = '2d' if ndims == 4 else '3d'
            flat_data = []
            if data.shape[1]==1:
                encode_gray = self.to_grayscale_state if encoding == 'amplitude' else self.to_FRQI_state
                for sample in data:
                    flat_data.append(encode_gray(sample[0], dim=dim, reordering=reordering))
            elif data.shape[1]==3:
                encode_color = self.to_color_state if encoding == 'amplitude' else self.to_MCRQI_state
                for sample in data:
                    flat_data.append(encode_color(sample, dim=dim, reordering=reordering))
            else:
                print(f'Unsupported data shape {data.shape}')
            return np.asarray(flat_data)
        else:
            print(f'Unsupported data shape {data.shape}')
            return

    def build_circuits_v2(
        self, data, params=None, *, return_overlap=False, encoding='amplitude', reordering='hierarchical',
    ):
        """Build a Qiskit circuit for one sample with hierarchical or linear spatial reordering."""
        if reordering not in ('hierarchical', 'linear'):
            raise ValueError("reordering must be 'hierarchical' or 'linear'")
        if params is None:
            params = {}

        # Add a batch axis to reuse the existing feature and image encodings.
        encoded = self.reshape_data_v2(data[np.newaxis, ...], encoding=encoding, reordering=reordering)
        if encoded is None or encoded.size == 0:
            raise ValueError(f'Cannot encode a sample with shape {data.shape}')
        state = encoded[0]
        self.update_nqb(state.size)

        # Generate the AQCE circuit and load it into Qiskit.
        aqce_params = params.get('aqce_params', self.default_params)
        qasm_circuit, _, _, overlap = self.create_qasm(state, aqce_params)
        circuit = qiskit.qasm2.loads(
            qasm_circuit, custom_instructions=qiskit.qasm2.LEGACY_CUSTOM_INSTRUCTIONS
        )

        # Optionally save OpenQASM 3 using the single sample's name and label.
        out_folder = params.get('out_folder')
        if out_folder:
            os.makedirs(out_folder, exist_ok=True)
            filename = f"{params.get('circuits_base_name', 'circ')}_0"
            labels = params.get('labels', [])
            if len(labels):
                filename = f'{filename}_{labels[0]}'
            with open(os.path.join(out_folder, f'{filename}.qasm'), 'w') as outfile:
                outfile.write(qiskit.qasm3.dumps(circuit))

        if return_overlap:
            return circuit, overlap
        return circuit
