import numpy as np
import matplotlib.pyplot as plt
from number_of_admissible_n_analisys import calculate_S
import itertools
import math
import os


def calculate_M(r: int, alpha: np.ndarray, d: int, n_hat: np.ndarray):
    """
    Calculate M(r, alpha, d, \bar n) \in \mathbb{N}.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alpha : np.ndarray
        Weight system matrix of shape (n, r)
    d : int
        Degree of the bundle
    n_ : np.ndarray
        Admissible matrix of shape (n, r)

    Returns
    -------
    M : int
    """

    assert alpha.shape == (n_hat.shape[0], r), "alpha must have shape (n, r)"
    assert alpha.shape == n_hat.shape, "alpha and n_ must have the same shape"

    r_prime = np.sum(n_hat[0])  # Get r'

    return math.floor((r_prime * (d + np.sum(alpha)) - r * np.sum(alpha * n_hat)) / r)


def calculate_M_fast(
    r: int, alpha: np.ndarray, d: int, n_hat: np.ndarray, r_prime: int
):
    """
    Calculate M(r, alpha, d, \bar n) \in \mathbb{N} faster by avoiding
     checks and unnecessary calculations.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alpha : np.ndarray
        Weight system matrix of shape (n, r)
    d : int
        Degree of the bundle
    n_ : np.ndarray
        Admissible matrix of shape (n, r)
    r_prime : int
        Sum of the first row of n_

    Returns
    -------
    M : int

    Exceptions
    ----------
        May raise an exception if the parameters are not of the correct shape.
    """

    return math.floor((r_prime * (d + np.sum(alpha)) - r * np.sum(alpha * n_hat)) / r)


def generate_admissible_matrices_fixed_r_prime(n: int, r: int, r_prime: int):
    """
    Generate all possible admissible matrices of shape (n, r) with a fixed
    sum of the first row.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    r_prime : int
        Sum of the first row of the admissible matrix

    Returns
    -------
    N_rp : Iterator[np.ndarray]
        All (r choose r')^n admissible matrices of shape (n, r) for a fixed
        r'.
    """

    # Generate all r choose r' combinations
    combs = itertools.combinations(range(r), r_prime)

    # Generate all possible variations with repetitions of the combinations
    variations = itertools.product(combs, repeat=n)

    # Fill the admissible matrices
    for variation in variations:
        # Generate the admissible matrix from the variation
        n_ = np.zeros((n, r), dtype=int)
        for i in range(n):
            for j in variation[i]:
                n_[i, j] = 1

        # Yield the admissible matrix
        yield n_


def generate_admissible_matrices(n: int, r: int):
    """
    Generate all possible admissible matrices of shape (n, r).
    All admissible matrices are those whose columns sum up to r',
    for r' = 1, ..., r-1.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix

    Returns
    -------
    N : np.ndarray
        Admissible tensor of shape (S, n, r), where S is the number of
        admissible matrices.
    """

    S = calculate_S(n, r, add_trivial_cases=False)
    N = np.zeros((S, n, r), dtype=int)

    # Generate all possible admissible matrices
    i = 0
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            N[i, :, :] = n_
            i += 1
    return N


def generate_M_vector(r: int, alpha: np.ndarray, d: int):
    """
    Generate the vector M(r, alpha, d) \in \mathbb{N}^S.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alpha : np.ndarray
        Weight system matrix of shape (n, r)
    d : int
        Degree of the bundle

    Returns
    -------
    M : list[int]
        Vector of shape (S,) containing the values of M(r, alpha, d)
        for all admissible matrices \bar n.
    """

    n = alpha.shape[0]  # Number of points

    M = []  # Vector of M(r, alpha, d) for all admissible matrices

    # Generate all possible admissible matrices
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            M.append(calculate_M_fast(r, alpha, d, n_, r_prime))
    return M


def generate_random_alpha_matrices(n: int, r: int, n_alphas: int, make_epsilons=True):
    """
    Generate n_alphas random alpha matrices.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate

    Returns
    -------
    alphas : np.ndarray
        Array of shape (n_alphas, n, r) containing the random alpha matrices.
    """

    # Random numbers between [0, 1)
    alphas = np.random.uniform(size=(n_alphas, n, r))
    if make_epsilons:
        alphas[:, :, 0] = 0

    # sort the alpha matrices
    alphas = np.sort(alphas, axis=2)

    return alphas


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
    alphas = generate_random_alpha_matrices(n, r, n_alphas, make_epsilons)

    # Calculate the hashes of the M vectors
    M_hashes = []
    for alpha in alphas:
        M = generate_M_vector(r, alpha, d)
        M_hashes.append(str(M))

    # Create the dictionary
    bomb_chamber_dict = {}
    for alpha, M_hash in zip(alphas, M_hashes):
        if M_hash in bomb_chamber_dict:
            bomb_chamber_dict[M_hash].append(alpha)
        else:
            bomb_chamber_dict[M_hash] = [alpha]

    return bomb_chamber_dict


def plot_bombed_chamber_n2_r2(n_alphas=1000):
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
            ax.scatter(epsilons[:, 0], epsilons[:, 1], label=f"M={M_hash}")
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")

        ax.set_title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        ax.legend(loc="upper left")

    return fig, axes


def plot_bombed_chamber_n3_r2(n_alphas=1000):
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
                label=f"M={M_hash}",
            )

            # Label x, y, z axis
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")
            ax.set_zlabel(r"$\epsilon_3$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        plt.legend(loc="upper left")

    return fig


def plot_bombed_chamber_n1_r3(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """

    n, r = 1, 3

    fig, axes = plt.subplots(1, r, figsize=(14, 5))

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
            ax.scatter(epsilons[:, 0], epsilons[:, 1], label=f"M={M_hash}")
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")

        ax.set_title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        ax.legend(loc="upper left")

    return fig, axes


def plot_bombed_chamber_n1_r4(n_alphas=1000):
    """
    Plot all points in each chamber with a different color.
    """

    n, r = 1, 4

    figs = []

    # For every degree d make a 3d scatter plot
    for d in range(r):
        # Generate the chambers
        bomb_chamber_dict = bomb_chambers(n, r, d, n_alphas)

        fig = plt.figure(figsize=(10, 6))

        # Figure title are the parameters
        plt.suptitle(f"Chambers for n={n}, r={r}")

        ax = plt.subplot(1, 1, 1, projection="3d")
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
                label=f"M={M_hash}",
            )

            # Label x, y, z axis
            ax.set_xlabel(r"$\epsilon_1$")
            ax.set_ylabel(r"$\epsilon_2$")
            ax.set_zlabel(r"$\epsilon_3$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        # plt.legend(loc="upper left")
        # Legend outside the plot to the left
        plt.legend(
            bbox_to_anchor=(1.1, 1),
            loc="upper left",
            borderaxespad=0.0,
            title="Legend",
        )

        # More margin to the right
        plt.subplots_adjust(right=0.6)

        figs.append(fig)

    return figs, ax


def get_planes_fixed_r2_simple(n: int, d: int):
    """
    Find all separating planes for:
        - |D| = n
        -  r = 2
        -  degree = d

    Returns:
    --------
    planes : list
        List of all separating planes with n-1 coefficients and the possible constant
        terms at the end.

    """

    # List of all separating planes
    planes = [[None] * n for _ in range(2 ** (n - 1))]

    # For all possible combinations of coefficients (0 is -1, 1 is 1)
    for p, coeffs in enumerate(itertools.product(range(2), repeat=n - 1)):
        b = sum(coeffs)

        # Check if there are even numbers between 1-b and n-b
        if (d + 1 - b) % 2 == 1 and (n - 1) <= 1:
            continue

        ks = [c for c in range(1 - b, n - b) if (c + d) % 2 == 0]

        for i in range(n - 1):
            planes[p][i] = (-1) ** (1 - coeffs[i])

        planes[p][-1] = ks

    return planes


# ---------------------------------------------------------------------------------------------
# PLOTS
fig, axes = plot_bombed_chamber_n1_r4(n_alphas=1000)

# plt.show()

for i, fig in enumerate(fig):
    fig.savefig(f"./images/bombed_chamber_n1_r4_d{i}.png", bbox_inches="tight")
# ---------------------------------------------------------------------------------------------

# matrices = generate_admissible_matrices(4, 4)
# print(matrices.shape)
# # print(matrices)

# # for m in matrices:
# #     print(m[:, 1:].reshape(-1))

# eps_matrices = matrices[:, :, 1:].reshape(len(matrices), -1)

# print(eps_matrices)

# # Find duplicates in the epsilons
# unique_epsilons = np.unique(eps_matrices, axis=0)
# print(unique_epsilons.shape)
# print(unique_epsilons)


# # Print repeated epsilons
# unique_epsilons = np.unique(eps_matrices, axis=0, return_counts=True)
# print(unique_epsilons[0][unique_epsilons[1] > 1])

# NEXT: Plot
# n = 3; r = 2; d = {0, 1} > 5 camaras

# NEXT: 4d
# Plot proyectando (57 camaras?)

# OBJETIVO:
# - fix r #camaras vs n
# - fix n #camaras vs r
