import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import XGate
from qiskit_algorithms.optimizers import ADAM
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as Estimator


class VQS:
    def __init__(self, num_qubits: int, gpu: bool = False, opt_precision: float = 0.001):
        self.num_qubits = num_qubits
        self.gpu = gpu
        self.opt_precision = opt_precision

        self._create_oracle()
        self._create_ansatz()
        self.z1_circ = self._create_opt_circ(phase_flip=False)
        self.z2_circ = self._create_opt_circ(phase_flip=True)
        self.total_shots = 0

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
        # calculating expectation values of optimizer circuits (<Z1> and <Z2>)
        obs = SparsePauliOp('I' * (self.num_qubits + 1) + 'Z')

        sim = AerSimulator(device='GPU' if self.gpu else 'CPU')
        est = Estimator.from_backend(sim)

        _z1_circ = transpile(self.z1_circ, sim)
        _z2_circ = transpile(self.z2_circ, sim)

        z1_exp = est.run([(_z1_circ, obs, theta)], precision=self.opt_precision).result()[0].data.evs
        z2_exp = est.run([(_z2_circ, obs, theta)], precision=self.opt_precision).result()[0].data.evs

        if self.opt_precision > 0.0:
            self.total_shots += np.ceil(1/(self.opt_precision ** 2))

        # calculating objective function from <Z1> and <Z2>
        f_theta = -.5 * (z1_exp - z2_exp)
        print('<Z1>: %f, <Z2>: %f, f(theta): %f' % (z1_exp, z2_exp, f_theta))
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
        self.total_shots += shots
        return result.get_counts()
