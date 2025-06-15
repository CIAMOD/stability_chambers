import os
import matplotlib.pyplot as plt
from time import perf_counter
from tree import Polytope, TreeNode, build_tree, get_simplex_inequalities
from utils import get_planes, count_planes
import math


def time_tree(n: int, r: int, n_times: int = 1, verbose: bool = True) -> TreeNode:
    if verbose:
        print(f"Computing tree for n={n}, r={r}")

    simplex_inequalities = get_simplex_inequalities(n, r - 1)
    simplex = Polytope(*simplex_inequalities)
    simplex.extreme()

    planes = get_planes(n, r, 0, use_epsilons=True)
    candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]

    times = []

    for _ in range(n_times):
        start = perf_counter()
        _, n_chambers = build_tree(simplex, candidate_hyperplanes)
        times.append(perf_counter() - start)

    if verbose:
        print(f"Found {n_chambers} chambers in {perf_counter() - start:.2f} s")
        print("Saving tree...")

    return n_chambers, sum(times) / len(times)


def time_tree_plot_fixed_n(n: int, r_max: int, n_times: int = 1):

    times = []
    n_chambers = []
    n_planes = []

    for r in range(3, r_max + 1):
        n_ch, time_taken = time_tree(n, r, n_times=n_times, verbose=False)
        times.append(time_taken)
        n_chambers.append(n_ch)
        n_planes.append(count_planes(n, r, verbose=False))

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].plot(range(3, r_max + 1), times, marker="o", label="Time taken (s)")
    axs[0].set_xlabel("r")
    axs[0].set_ylabel("Time (s)")
    axs[0].set_title(f"Time taken to build tree for n={n}")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(
        range(3, r_max + 1),
        [
            t / (nch * math.log2(nch))
            for t, nch, npl in zip(times, n_chambers, n_planes)
        ],
        marker="x",
        label="Time per chamber (s)",
    )
    axs[1].set_xlabel("r")
    axs[1].set_ylabel("Time (s)")
    axs[1].set_title("Time per chamber")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

    # Save the plot
    if not os.path.exists("images/performance"):
        os.makedirs("images/performance")
    plt.savefig(f"images/performance/tree_time_n{n}_r{r_max}_{n_times}times.png")


# Same for 1<n<6, r=2
def time_tree_plot_fixed_r(n_max: int, r: int, n_times: int = 1):
    times = []
    n_chambers = []
    n_planes = []

    for n in range(2, n_max + 1):
        n_ch, time_taken = time_tree(n, r, n_times=n_times, verbose=False)
        times.append(time_taken)
        n_chambers.append(n_ch)
        n_planes.append(count_planes(n, r, verbose=False))

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].plot(range(2, n_max + 1), times, marker="o", label="Time taken (s)")
    axs[0].set_xlabel("n")
    axs[0].set_ylabel("Time (s)")
    axs[0].set_title(f"Time taken to build tree for r={r}")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(
        range(2, n_max + 1),
        [
            t / (nch * math.log2(nch))
            for t, nch, npl in zip(times, n_chambers, n_planes)
        ],
        marker="x",
        label="Time per chamber (s)",
    )
    axs[1].set_xlabel("n")
    axs[1].set_ylabel("Time (s)")
    axs[1].set_title("Time per chamber")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

    # Save the plot
    if not os.path.exists("images/performance"):
        os.makedirs("images/performance")
    plt.savefig(f"images/performance/tree_time_n{n_max}_r{r}_{n_times}times.png")


# time_tree_plot_fixed_n(1, 7, 10)  # Example usage for n=1, r<=8
time_tree_plot_fixed_r(6, 2, 3)  # Example usage for n=1, r<=8
