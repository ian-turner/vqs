import numpy as np
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

from vqs import VQS


def main():
    parser = ArgumentParser()
    parser.add_argument('-n', '--num_qubits', type=int, default=5)
    parser.add_argument('-k', '--max_itrs', type=int, default=300)
    args = parser.parse_args()

    search = VQS(args.num_qubits)
    search.optimize(max_itrs=args.max_itrs)
    counts = search.run()

    plot_histogram(counts)
    plt.show()


if __name__ == '__main__':
    main()
