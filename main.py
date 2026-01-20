import numpy as np
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

from vqs import VQS


def main():
    # parsing command line arguments
    parser = ArgumentParser()
    parser.add_argument('-n', '--num_qubits', type=int, default=5)
    parser.add_argument('-k', '--max_itrs', type=int, default=300)
    parser.add_argument('-g', '--gpu', action='store_true')
    parser.add_argument('--opt_precision', type=float, default=0.001)
    parser.add_argument('--search_shots', type=int, default=1000)
    parser.add_argument('--save', type=str)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()

    # running VQS
    search = VQS(args.num_qubits, gpu=args.gpu, opt_precision=args.opt_precision)
    search.optimize(max_itrs=args.max_itrs)
    counts = search.run(shots=args.search_shots)

    # plotting counts
    num_correct = counts['1' * args.num_qubits]
    print('Total shots: %d' % search.total_shots)
    print('Num correct = %d/%d' % (num_correct, args.search_shots))
    if args.save:
        plot_histogram(counts)
        plt.savefig(args.save)
    
    if args.show:
        plot_histogram(counts)
        plt.show()


if __name__ == '__main__':
    main()
