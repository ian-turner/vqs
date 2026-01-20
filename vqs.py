import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import XGate
from qiskit_algorithms.optimizers import ADAM
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator



class VQS:
    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self._create_oracle()
        self._create_ansatz()
        self.z1_circ = self._create_opt_circ(phase_flip=False)
        self.z2_circ = self._create_opt_circ(phase_flip=True)

    def _create_oracle(self):
        # creating circuit object
        qs = QuantumRegister(self.num_qubits + 1)
        circ = QuantumCircuit(qs, name='Or')

        # oracle for the all 1 state
        circ.append(XGate().control(self.num_qubits), qs[::-1])
        self.oracle = circ

    def _create_ansatz(self):
        # creating parametrized circuit object
        qs = QuantumRegister(self.num_qubits + 1)
        circ = QuantumCircuit(qs, name='U(theta)')
        params = ParameterVector('theta', self.num_qubits + 1)
        
        # applying rotation operators
        for i, q in enumerate(qs):
            circ.ry(params[i], q)

        # applying CNOTs
        for i in range(len(qs)-1):
            circ.cx(qs[i], qs[i+1])

        self.u_ansatz = circ
        self.params = params

    def _create_opt_circ(self, phase_flip: bool = False):
        # creating circuit object
        qs = QuantumRegister(self.num_qubits + 2)
        circ = QuantumCircuit(qs)

        circ.h(qs[0])
        circ.h(qs[2:])
        circ.append(self.oracle, qs[1:])
        circ.append(self.u_ansatz.control(1), qs)

        if phase_flip:
            circ.cz(qs[0], qs[1])

        circ.h(qs[0])

        return circ

    def _create_return_circ(self):
        # creating circuit object
        qs = QuantumRegister(self.num_qubits + 1)
        bs = ClassicalRegister(self.num_qubits)
        circ = QuantumCircuit(qs, bs)
        circ.h(qs[1:])
        circ.append(self.oracle, qs)
        circ.append(self.u_ansatz, qs)
        circ.measure(qs[1:], bs)
        return circ.assign_parameters({self.params: self.theta_opt})

    def _objective_fn(self, theta: NDArray):
        # calculating expectation values of optimizer circuits
        obs = SparsePauliOp('I' * (self.num_qubits + 1) + 'Z')
        state_z1 = Statevector(self.z1_circ.assign_parameters({self.params: theta}))
        z1_exp = state_z1.expectation_value(obs)
        state_z2 = Statevector(self.z2_circ.assign_parameters({self.params: theta}))
        z2_exp = state_z2.expectation_value(obs)
        f_theta = -.5 * ((z1_exp - z2_exp).real)
        print('f(theta): %f' % f_theta)
        return f_theta

    def optimize(self, max_itrs: int = 100):
        # optimizing theta parameters
        optim = ADAM(maxiter=max_itrs, lr=0.01, amsgrad=True)
        results = optim.minimize(fun=self._objective_fn, x0=np.zeros(self.num_qubits + 1))
        self.theta_opt = results.x

    def run(self, shots: int = 1000):
        # running optimized circuit
        return_circ = self._create_return_circ()
        sim = AerSimulator()
        result = sim.run(return_circ.decompose(), shots=shots).result()
        return result.get_counts()
