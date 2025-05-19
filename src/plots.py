import json
import math
import os
import matplotlib.pyplot as plt
from utils import (
    get_plane_intercept_bounds,
    get_random_alpha_matrices,
    generate_admissible_matrices_fixed_r_prime,
)
import numpy as np


def is_valid_admissible_matrix(n_: np.ndarray, r: int, r_prime: int, d: int) -> bool:
    """
    Check if the given matrix is admissible for the given parameters.
    """
    lower, upper = get_plane_intercept_bounds(r_prime - r * n_)

    ks = [kp for kp in range(lower, upper + 1) if (kp + r_prime * d) % r == 0]

    return len(ks) > 0


def get_M_hat_vector(
    r: int, alpha: np.ndarray, d: int, keep_redundant: bool = True
) -> list:
    """
    Generate the M vector for a given alpha matrix and degree d.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alpha : np.ndarray
        Alpha matrix
    d : int
        Degree of the bundle

    Returns
    -------
    M : np.ndarray
        M vector
    """
    # Calculate the M vector
    n = alpha.shape[0]
    M = []
    for r_prime in range(r // 2 + 1):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, True):
            if not keep_redundant and not is_valid_admissible_matrix(n_, r, r_prime, d):
                continue
            num = r_prime * d + r_prime * np.sum(alpha) - r * np.sum(n_ * alpha)
            M.append(int(math.floor(num / r)))
    return M


def bomb_chambers(n: int, r: int, d: int, n_alphas: int, make_epsilons=True):
    """
    Generate n_alphas random alpha matrices and calculate the M vector
    for each of them. Return a dictionary containing the M vectors hashes as keys and the points
    belonging to each hash as values.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    d : int
        Degree of the bundle
    n_alphas : int
        Number of random alpha matrices to generate

    Returns
    -------
    bomb_chamber_dict : dict
        Dictionary containing the M vectors hashes as keys and the points
        belonging to each hash as values.
    """
    # Generate the random alpha matrices
    alphas = get_random_alpha_matrices(n_alphas, n, r, make_epsilons)

    # Calculate the hashes of the M vectors
    M_hashes = []
    for alpha in alphas:
        M = get_M_hat_vector(r, alpha, d, keep_redundant=True)
        M_hashes.append(str(M))

    # Create the dictionary
    bomb_chamber_dict = {}
    for alpha, M_hash in zip(alphas, M_hashes):
        if M_hash in bomb_chamber_dict:
            bomb_chamber_dict[M_hash].append(alpha)
        else:
            bomb_chamber_dict[M_hash] = [alpha]

    return bomb_chamber_dict


def plot_bombed_chambers_n2_r2(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 2, 2

    fig, axes = plt.subplots(1, r, figsize=(12, 6))

    # Figure title are the parameters
    fig.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        ax = axes[d]

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)

            # Get the two dimensions
            epsilons = alphas[:, :, 1:].reshape(-1, 2)

            # Plot the chamber
            ax.scatter(
                epsilons[:, 0], epsilons[:, 1], label=r"$\hat{M}$" + f"={M_hash}"
            )
            ax.set_xlabel(r"$\epsilon_1=\alpha_{12}-\alpha_{11}$")
            ax.set_ylabel(r"$\epsilon_2=\alpha_{22}-\alpha_{21}$")

        ax.set_title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        ax.legend(loc="upper left")
        ax.set_aspect("equal")

    fig.savefig(f"./images/chambers_n2_r2.png", bbox_inches="tight")

    return fig, axes


def plot_bombed_chambers_n1_r3(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 1, 3

    fig, axes = plt.subplots(1, r, figsize=(12, 4))
    fig.subplots_adjust(wspace=0.2)  # Increase separation between subplots

    # Figure title are the parameters
    # fig.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        ax = axes[d]

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)

            # Get the two dimensions
            epsilons = alphas[:, :, 1:].reshape(-1, 2)

            # Plot the chamber
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                label=r"$\overline{M}$" + f"={M_hash}",
                # Change \overline to \hat if M is not reduced
            )
            ax.set_xlabel(r"$\epsilon_1=\alpha_{12}-\alpha_{11}$", labelpad=1)
            ax.set_ylabel(r"$\epsilon_2=\alpha_{22}-\alpha_{21}$", labelpad=2)

        ax.set_title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        ax.legend(loc="lower right")
        ax.set_aspect("equal")

    fig.savefig(
        f"./images/chambers_n1_r3_transparent.svg",
        bbox_inches="tight",
        transparent=True,
    )

    return fig, axes


def plot_bombed_chambers_n3_r2(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 3, 2

    fig = plt.figure(figsize=(12, 6))

    # Figure title are the parameters
    plt.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d make a 3d scatter plot
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        ax = plt.subplot(1, r, d + 1, projection="3d")
        # Limit the axis
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        print(type(ax))

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)

            # Get the two dimensions
            epsilons = alphas[:, :, 1:].reshape(-1, 3)

            # 3d scatter plot
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                epsilons[:, 2],
                label=r"$\hat{M}$" + f"={M_hash}",
            )

            # Label x, y, z axis
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")
            ax.set_zlabel(r"$\epsilon_3$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        plt.legend(loc="upper left")

    fig.savefig(f"./images/chambers_n3_r2.png", bbox_inches="tight")

    return fig


def plot_bombed_chambers_n1_r4(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 1, 4

    fig = plt.figure(figsize=(12, 12))

    # Figure title are the parameters
    plt.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d make a 3d scatter plot
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        ax = plt.subplot(2, 2, d + 1, projection="3d")
        # Limit the axis
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_zlim([0, 1])

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)

            # Get the two dimensions
            epsilons = alphas[:, :, 1:].reshape(-1, 3)

            # 3d scatter plot
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                epsilons[:, 2],
                label=r"$\hat{M}$" + f"={M_hash}",
            )

            # Label x, y, z axis
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")
            ax.set_zlabel(r"$\epsilon_3$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        plt.legend(loc=[0.5, 0.2], framealpha=1)

    fig.savefig(f"./images/chambers_n1_r4.png", bbox_inches="tight")

    return fig


def isomorphisms_per_automorphisims():
    """
    Create a table where x axis is a certain number of (n, r) pairs
    and y axis is the number of automorphisms and values are the number of isomorphisms.
    """

    # nr_pairs = [(1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3)]

    # Read data/morph_info_n{n}_r{r}.json
    # for n, r in nr_pairs:
    #     filename = f"data/morph_info_n{n}_r{r}.json"

    # Iterate all files with morph info
    for filename in os.listdir("data"):
        if not filename.startswith("morph_info"):
            continue
        n, r = int(filename[12]), int(filename[15])
        isomorphisms = {}
        with open(f"data/{filename}", "r") as f:
            graph_info = json.load(f)
            for cc in graph_info["connected_components"]:
                if cc["n_automorphisms"] not in isomorphisms:
                    isomorphisms[cc["n_automorphisms"]] = 0
                isomorphisms[cc["n_automorphisms"]] += 1

        print(f"n={n}, r={r}")
        # print(isomorphisms) print dict with keys sorted
        print(
            "{" + ", ".join(f"{k}: {v}" for k, v in sorted(isomorphisms.items())) + "}"
        )


if __name__ == "__main__":
    # plot_bombed_chambers_n2_r2()
    # plot_bombed_chambers_n3_r2()
    # plot_bombed_chambers_n1_r3(n_alphas=2000)
    # plot_bombed_chambers_n1_r4()

    # isomorphisms_per_automorphisims()
    # plot_bombed_chambers_n1_r4()
    plot_bombed_chambers_n3_r2()
