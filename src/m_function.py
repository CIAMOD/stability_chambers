import numpy as np
import matplotlib.pyplot as plt
from number_of_admissible_n_analisys import calculate_S
import itertools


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

    return int((r_prime * (d + np.sum(alpha)) - r * np.sum(alpha * n_hat)) / r)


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

    return int((r_prime * (d + np.sum(alpha)) - r * np.sum(alpha * n_hat)) / r)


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
        Admissible tensor of shape (n, r, S), where S is the number of
        admissible matrices.
    """

    S = calculate_S(n, r, add_trivial_cases=False)
    N = np.zeros((n, r, S), dtype=int)

    # Generate all possible admissible matrices
    i = 0
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            N[:, :, i] = n_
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


def generate_random_alpha_matrices(n: int, r: int, n_alphas: int):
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

    # sort the alpha matrices
    alphas = np.sort(alphas, axis=2)

    return alphas


def bomb_chamber(n: int, r: int, d: int, n_alphas: int):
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
    alphas = generate_random_alpha_matrices(n, r, n_alphas)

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


def plot_bombed_chamber_2d(n_alphas=1000):
    """
    For the values of:
        n = 2
        r = 2
        d = {0, 1}

    Plot all points in each chamber with a different color.
    """

    n = 2
    r = 2
    d_max = 1

    plt.figure(figsize=(12, 6))

    # Figure title are the parameters
    plt.suptitle(f"Chambers for n={n}, r={r}")

    # For every degree d
    for d in range(d_max + 1):
        # Generate the chambers
        bomb_chamber_dict = bomb_chamber(n, r, d, n_alphas)

        plt.subplot(1, d_max + 1, d + 1)

        # For every chamber
        for M_hash, alphas in bomb_chamber_dict.items():
            # Convert alphas to epsilons
            alphas = np.array(alphas)
            alphas[:, :, 1] -= alphas[:, :, 0]

            # Plot the chamber
            plt.scatter(alphas[:, 0, 1], alphas[:, 1, 1], label=f"M={M_hash}")
            plt.xlabel(r"$\epsilon_1$")
            plt.ylabel(r"$\epsilon_2$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        plt.legend(loc="upper left")

    # Save as png
    print(f"Saving ../images/bombed_chamber_2d.png")
    plt.savefig(f"./bombed_chamber_2d.png")
    plt.close()


plot_bombed_chamber_2d(1000)

# NEXT: Plot
# n = 3; r = 2; d = {0, 1} > 5 camaras

# NEXT: 4d
# Plot proyectando (57 camaras?)

# OBJETIVO:
# - fix r #camaras vs n
# - fix n #camaras vs r
