import numpy as np
from number_of_admissible_n_analisys import calculate_S, nchoosek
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

    alpha_shape = alpha.shape
    n_hat_shape = n_hat.shape

    n = n_hat_shape[0]  # Number of points

    assert alpha_shape[0] == n, "alpha must be of shape (n, r)"
    assert alpha_shape[1] == r, "alpha must be of shape (n, r)"
    assert alpha_shape == n_hat_shape, "alpha and n_ must have the same shape"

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
    M : np.ndarray
        Vector of shape (S,) containing the values of M(r, alpha, d)
        for all admissible matrices \bar n.
    """

    n = alpha.shape[0]  # Number of points
    S = calculate_S(n, r, add_trivial_cases=False)  # Size of the vector

    M = np.zeros(S, dtype=int)

    # Generate all possible admissible matrices
    i = 0
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            M[i] = calculate_M_fast(r, alpha, d, n_, r_prime)
            i += 1
    return M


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

    # Generate n_alphas random alpha matrices
    alphas = np.random.uniform(size=(n_alphas, n, r))

    # Add combination of edge cases with alphas = 0 or 1

    # Variations of 2 elements with repetitions
    variations = itertools.product([0, 1], repeat=r)
    # Repeat for each n
    variations = itertools.product(variations, repeat=n)

    trivial = np.zeros((2 ** (n * r), n, r))

    for i, variation in enumerate(variations):
        trivial[i, :, :] = np.array(variation).reshape(n, r)

    print(trivial.shape)
    print(trivial)

    for trivial_case in trivial:
        print("M vector for trivial case:")
        print(trivial_case[:, 1] - trivial_case[:, 0])
        print(
            generate_M_vector(r, trivial_case, d),
        )

    # Concatenate the trivial cases with the random alphas
    alphas = np.concatenate((alphas, trivial), axis=0)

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

    import matplotlib.pyplot as plt

    n = 2
    r = 2
    d_max = 1

    plt.figure(figsize=(12, 6))

    # Figure title are the parameters
    plt.suptitle(f"Chambers for |D|={n}, r={r}")

    for d in range(d_max + 1):
        bomb_chamber_dict = bomb_chamber(n, r, d, n_alphas)

        plt.subplot(1, d_max + 1, d + 1)
        for M_hash, alphas in bomb_chamber_dict.items():
            # Alpha is a matrix of shape (n, r)
            # We can substract the min element of each row
            # and plot only epsilon_1 vs epsilon_2
            alphas = np.array(alphas)

            # # Sort the alphas
            # alphas = np.sort(alphas, axis=2)

            # # Substract the min element of each row
            # alphas -= np.min(alphas, axis=2)[:, :, np.newaxis]

            # Substract first row from second row
            alphas[:, :, 1] -= alphas[:, :, 0]

            # Scale points inversely proportional to the number of points

            plt.scatter(alphas[:, 0, 1], alphas[:, 1, 1], label=f"M={M_hash}")
            plt.xlabel(r"$\epsilon_1$")
            plt.ylabel(r"$\epsilon_2$")

        plt.title(f"{len(bomb_chamber_dict)} chambers with d={d}")
        # Legend top right
        plt.legend(loc="upper left")
    plt.show()


# generate_admissible_matrices(3, 2)
n = 2
r = 2
d = 0

M1 = generate_M_vector(r, np.array([[0, 0], [0, 0]]), d)
M2 = generate_M_vector(r, np.array([[0, 1], [0, 1]]), d)

print(M1, M1.data, str(M1))
print(M2, M2.data, str(M2))

plot_bombed_chamber_2d()
