import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np

try:
    from src.utils import (
        generate_admissible_matrices_fixed_r_prime,
        get_plane_intercept_bounds,
        get_random_alpha_matrices,
    )
except ImportError:
    from utils import (
        generate_admissible_matrices_fixed_r_prime,
        get_plane_intercept_bounds,
        get_random_alpha_matrices,
    )

OUT_FOLDER = "images/montecarlo/"
KEEP_REDUNDANT = True

# Using seaborn's style
plt.style.use("seaborn-v0_8")


def is_redundant_admissible_matrix(
    n_: np.ndarray, r: int, r_prime: int, d: int
) -> bool:
    """
    Check if the given matrix is admissible for the given parameters.
    """
    lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
    ks = [kp for kp in range(lower + 1, upper) if (kp + r_prime * d) % r == 0]
    return len(ks) == 0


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
    for r_prime in range(1, r):  # // 2 + 1):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
            if not keep_redundant and is_redundant_admissible_matrix(n_, r, r_prime, d):
                continue
            num = r_prime * d + r_prime * np.sum(alpha) - r * np.sum(n_ * alpha)
            M.append(int(math.floor(num / r)))
    return M


def bomb_chambers(n: int, r: int, d: int, n_alphas: int, make_epsilons=True):
    """
    Generate n_alphas random alpha matrices and calculate the M vector
    for each of them. Return a dictionary containing the M vectors hashes as keys and the points belonging to each hash as values.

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
        M = get_M_hat_vector(r, alpha, d, KEEP_REDUNDANT)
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
            label = (
                r"$\overline{M}$" + f"={M_hash}"
                if KEEP_REDUNDANT
                else r"$\hat{M}$" + f"={M_hash}"
            )
            ax.scatter(epsilons[:, 0], epsilons[:, 1], label=label)
            ax.set_xlabel(r"$\alpha_{2}(x_1)$")
            ax.set_ylabel(r"$\alpha_{2}(x_2)$")

        ax.set_title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        ax.legend(
            loc="upper left",
            frameon=True,
            fontsize=12,
            shadow=True,
            framealpha=0.9,
            bbox_to_anchor=(0.05, 0.95),
            handletextpad=-0.1,
        )
        ax.set_aspect("equal")

        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)

    # Add space between subplots
    fig.subplots_adjust(wspace=0.5)

    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, f"chambers_n{n}_r{r}.png")
    fig.savefig(out_path, bbox_inches="tight")

    plt.show()


def plot_bombed_chambers_n1_r3(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 1, 3

    fig, axes = plt.subplots(1, r, figsize=(12, 4))
    fig.subplots_adjust(wspace=0.25)  # Increase separation between subplots

    # Set font size for axes titles and labels
    plt.rcParams.update({"font.size": 16})

    # Figure title are the parameters
    fig.suptitle(f"$n={n}$, $r={r}$")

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
            label = (
                r"$\overline{M}=$" + f"{M_hash}"
                if KEEP_REDUNDANT
                else r"$\hat{M}=$" + f"{M_hash}"
            )
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                label=label,
            )

        ax.set_xlabel(r"$\alpha_{2}(x_1)$")
        ax.set_ylabel(r"$\alpha_{3}(x_1)$")
        ax.set_xlim(-0.03, 1.02)
        ax.set_ylim(-0.02, 1.03)
        ax.set_title(f"$d={d}$", fontsize=14)
        ax.legend(
            handletextpad=0,
            loc="lower right",
            frameon=True,
            framealpha=0.9,
            shadow=True,
            bbox_to_anchor=(1.125, -0.01),
            fontsize=13,
            # Padding between frame border and legend text
            handlelength=1,
        )
        ax.set_aspect("equal")

    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, f"chambers_n{n}_r{r}.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=1000)

    plt.show()


def plot_bombed_chambers_n1_r3_d0(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 1, 3

    fig = plt.figure(figsize=(6, 6))

    # No padding between axes and window
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)

    # Set font size for axes titles and labels
    plt.rcParams.update({"font.size": 16})

    # Figure title are the parameters
    fig.suptitle("$n=$1, $r=$3, $d=$0")

    ax = fig.add_subplot(111)
    ax.set_aspect("equal")

    # Generate the chambers
    bomb_chamber_dict = bomb_chambers(n, r, 0, n_alphas)

    # For every chamber
    for M_hash, alphas in bomb_chamber_dict.items():
        # Convert alphas to epsilons
        alphas = np.array(alphas)

        # Get the two dimensions
        epsilons = alphas[:, :, 1:].reshape(-1, 2)

        # Plot the chamber
        label = (
            r"$\overline{M}=$" + f"{M_hash}"
            if KEEP_REDUNDANT
            else r"$\hat{M}=$" + f"{M_hash}"
        )
        ax.scatter(
            epsilons[:, 0],
            epsilons[:, 1],
            label=label,
        )

    ax.set_xlabel(r"$\alpha_{2}(x_1)$")
    ax.set_ylabel(r"$\alpha_{3}(x_1)$")
    ax.set_xlim(-0.03, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(
        handletextpad=0,
        loc="lower right",
        frameon=True,
        framealpha=0.9,
        shadow=True,
        bbox_to_anchor=(1.3, 0.05),
        fontsize=22,
        # Padding between frame border and legend text
        handlelength=1.5,
        markerscale=1.5,
        handleheight=1.2,
    )
    ax.set_aspect("equal")

    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, f"chambers_n{n}_r{r}_d0.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=1000)

    plt.show()


def plot_bombed_chambers_n3_r2(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 3, 2

    fig = plt.figure(figsize=(10, 7))
    fig.subplots_adjust(right=0.75)

    # Figure title are the parameters
    plt.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d make a 3d scatter plot
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        ax = plt.subplot(r, 1, d + 1, projection="3d")
        # Limit the axis
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)

            # Get the two dimensions
            epsilons = alphas[:, :, 1:].reshape(-1, 3)

            # 3d scatter plot
            label = (
                r"$\overline{M}$" + f"={M_hash}"
                if KEEP_REDUNDANT
                else r"$\hat{M}$" + f"={M_hash}"
            )
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                epsilons[:, 2],
                label=label,
            )

        # Label x, y, z axis
        ax.set_xlabel(r"$\alpha_{2}(x_1)$")
        ax.set_ylabel(r"$\alpha_{2}(x_2)$")
        ax.set_zlabel(r"$\alpha_{2}(x_3)$")

        # Label closer to the axes
        ax.xaxis.labelpad = -15
        ax.yaxis.labelpad = -15
        ax.zaxis.labelpad = -15

        # No ticks labels
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.05, 0.5),
            borderaxespad=0.0,
            fontsize=10,
        )
        ax.set_facecolor("white")
        dark_gray = (0.9, 0.9, 0.9, 1.0)  # RGB + alpha = opaque dark gray

        ax.xaxis.set_pane_color(dark_gray)
        ax.yaxis.set_pane_color(dark_gray)
        ax.zaxis.set_pane_color(dark_gray)

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")

    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, f"chambers_n{n}_r{r}.png")
    fig.savefig(out_path, bbox_inches="tight", transparent=False, dpi=1000)

    plt.show()


def plot_bombed_chambers_n1_r4(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """
    n, r = 1, 4

    fig = plt.figure(figsize=(11, 10))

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
            label = (
                r"$\overline{M}$" + f"={M_hash}"
                if KEEP_REDUNDANT
                else r"$\hat{M}$" + f"={M_hash}"
            )
            ax.scatter(
                epsilons[:, 0],
                epsilons[:, 1],
                epsilons[:, 2],
                label=label,
            )

        # Label x, y, z axis
        ax.set_xlabel(r"$\alpha_{2}(x_1)$")
        ax.set_ylabel(r"$\alpha_{3}(x_1)$")
        ax.set_zlabel(r"$\alpha_{4}(x_1)$")

        # Label closer to the axes
        ax.xaxis.labelpad = -10
        ax.yaxis.labelpad = -10
        ax.zaxis.labelpad = -10

        # No ticks labels
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        ax.legend(
            loc="upper left",
            frameon=True,
            fontsize=8,
            shadow=True,
            framealpha=0.8,
            handletextpad=-0.1,
            bbox_to_anchor=(0.4, 0.5),
        )

        ax.set_facecolor("white")
        dark_gray = (0.9, 0.9, 0.9, 1.0)  # RGB + alpha = opaque dark gray

        ax.xaxis.set_pane_color(dark_gray)
        ax.yaxis.set_pane_color(dark_gray)
        ax.zaxis.set_pane_color(dark_gray)

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")

    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, f"chambers_n{n}_r{r}.png")
    fig.savefig(out_path, bbox_inches="tight", transparent=False, dpi=1000)

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and plot bombed chambers.")
    parser.add_argument(
        "--plot",
        choices=["n2_r2", "n1_r3", "n3_r2", "n1_r4"],
        required=True,
        help="Specify which plot to generate (e.g., n2_r2, n1_r3, n3_r2, n1_r4).",
    )
    parser.add_argument(
        "--n_alphas",
        type=int,
        default=1000,
        help="Number of random alpha matrices to generate (default: 1000).",
    )
    args = parser.parse_args()

    if args.plot == "n2_r2":
        plot_bombed_chambers_n2_r2(args.n_alphas)
    elif args.plot == "n1_r3":
        plot_bombed_chambers_n1_r3_d0(args.n_alphas)
    elif args.plot == "n3_r2":
        plot_bombed_chambers_n3_r2(args.n_alphas)
    elif args.plot == "n1_r4":
        plot_bombed_chambers_n1_r4(args.n_alphas)
