from time import perf_counter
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


def calculate_M_vector(n, r, d, alpha):
    """
    Calculate the vector M(r, alpha, d) \in \mathbb{N}^S.

    Parameters
    """
    M = []  # Vector of M(r, alpha, d) for all admissible matrices
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            M.append(calculate_M_fast(r, alpha, d, n_, r_prime))

    return M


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

    fig.savefig(f"./images/bombed_chamber_n2_r2.png", bbox_inches="tight")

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

    fig.savefig(f"./images/bombed_chamber_n3_r2.png", bbox_inches="tight")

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

    fig.savefig(f"./images/bombed_chamber_n1_r3.png", bbox_inches="tight")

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


def get_planes(n: int, r: int, d: int):
    """
    Find all separating planes for:
        - |D| = n
        -  r = r
        -  degree = d

    Returns:
    --------
    planes : list
        List of all separating planes with n-1 coefficients and the possible constant
        terms at the end.
    """
    print(f"n={n}, r={r}, d={d}")
    planes = []
    for r_prime in range(1, r):  # Remove the odd symmetry
        print(f"r_prime={r_prime}")
        new_planes = []
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            n_eps = n_[:, 1:].flatten()

            # Normal vector
            v = r_prime - r * n_eps

            # Constant terms
            b = n_eps.sum()  # Number of ones in n_
            a = n * (r - 1) - b  # Number of zeros in n_

            lower = -b * (r - r_prime) + 1
            upper = a * (r_prime) - 1

            print(v, list(range(lower, upper + 1)))

            ks = [kp for kp in range(lower, upper + 1) if (kp + r_prime * d) % r == 0]

            if len(ks) > 0:
                new_planes.append((list(v), ks))

        # Remove the even symmetry
        if r_prime * 2 == r:
            new_planes = new_planes[: len(new_planes) // 2]

        planes += new_planes

    return planes


def count_planes(n: int, r: int, d: int):
    """
    Count the number of planes for a given n, r, d

    Parameters
    ----------
    n : int
    r : int
        Rank of the matrix
    d : int
        Degree of the bundle

    Returns:
    --------
    n_planes : int
        Number of planes
    """

    n_planes = 0
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        new_planes = 0
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            n_eps = n_[:, 1:].flatten()

            b = n_eps.sum()  # Number of ones in n_
            a = n * (r - 1) - b  # Number of zeros in n_

            lower = -b * (r - r_prime) + 1  # Lower bound for the constant term
            upper = a * (r_prime) - 1  # Upper bound for the constant term

            for kp in range(lower, upper + 1):
                if (kp + r_prime * d) % r == 0:
                    new_planes += 1

        # Remove the even symmetry
        if r_prime * 2 == r:
            new_planes = new_planes // 2

        n_planes += new_planes

    return n_planes


def count_chambers(n: int, r: int, d: int, n_alphas: int):
    """
    Count the number of chambers for a given n, r, d and n_alphas

    Parameters
    ----------
    n : int
    r : int
        Rank of the matrix
    d : int
        Degree of the bundle
    n_alphas : int
        Number of random alpha matrices to generate

    Returns:
    --------
    n_chambers : int
        Number of chambers
    chambers : dict
        Dictionary containing the chambers. The keys are the M vectors hashes and the values
        are the alpha matrices belonging to each chamber.
    """

    # Generate the random alpha matrices
    alphas = generate_random_alpha_matrices(n, r, n_alphas, True)

    M = [[] for _ in range(n_alphas)]  # Vector M for each alpha matrix
    # Generate all possible admissible matrices
    for r_prime in range(1, r):
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
            for i, alpha in enumerate(alphas):
                M[i].append(calculate_M_fast(r, alpha, d, n_, r_prime))

    # print(calculate_M_fast(r, alphas[0], d, np.ones((n, r)), r_prime))

    # # Calculate the hashes of the M vectors
    # chambers = set([str(m) for m in M])

    # Dictionary with unique M vectors and one representative alpha matrix
    chambers = {}
    for i, m in enumerate(M):
        m_hash = str(m)
        chambers[m_hash] = alphas[i]

    for m_hash, alpha in chambers.items():
        # print(m_hash, calculate_M_fast(r, alpha, d, np.ones((n, r)), r_prime))
        M = eval(m_hash)
        # assert M[0] + M[-1] == d - 1, "M[0] + M[-1] != d - 1"
        print(M, "cte =", M[0] + M[-1])

    return len(chambers), chambers


def my_upper_bound(n: int, r: int):
    """
    Calculate the upper bound for the number of chambers for a given n, r, d
    Use the upper bound for the number of planes. Each new plane create maximum four chambers.
    Returns:
    --------
    upper_bound : int
        Upper bound for the number of chambers
    """

    # Max number of planes
    max_planes = 0
    for rp in range(1, r):
        # Max number of intercepts
        max_intercepts = 2 * n * rp * (r - rp) // r
        # Number of normal vectors
        n_normal_vectors = math.comb(r, rp) ** n
        if rp * 2 == r:
            n_normal_vectors = n_normal_vectors // 2

        max_planes += max_intercepts * n_normal_vectors

    # Max number of chambers
    upper_bound = 0
    dimensions = n * (r - 1)
    for dim in range(dimensions + 1):
        upper_bound += math.comb(max_planes, dim)

    return upper_bound, max_planes


def bound_planes(n: int, r: int):
    """
    Calculate the upper bound for the number of chambers for a given n, r, d
    Use the upper bound for the number of planes. Each new plane create maximum four chambers.
    Returns:
    --------
    lower_bound : int
    upper_bound : int
        Upper bound for the number of chambers
    """

    # Min and Max number of planes
    min_planes, max_planes = 0, 0
    for rp in range(1, r // 2 + 1):  # Remove the odd symmetry
        # Min and max number of intercepts
        Lmin = n * (r - 1) * rp + n * (rp - 1) * (r - 2 * rp)
        Lmax = n * rp * (2 * (r - rp) - 1)

        Imin = math.floor((Lmin - 2) / r)
        Imax = math.floor((Lmax - 2) / r) + 1

        # print(f"rp={rp}, Lmin={Lmin}, Lmax={Lmax}, Imin={Imin}, Imax={Imax}")

        # Number of normal vectors with r'
        n_normal_vectors = math.comb(r, rp) ** n

        if rp * 2 == r:  # Remove the even symmetry
            n_normal_vectors = n_normal_vectors // 2

        min_planes += Imin * n_normal_vectors
        max_planes += Imax * n_normal_vectors

    return min_planes, max_planes


def number_of_chambers_fixed_n1(r_max: int, n_alphas: int):
    """
    Count the number for all possible values of r,d fixing n=1
    Returns:
    --------
    n_chambers : np.ndarray
        Array of shape (r_max, r_max) containing the number of chambers for each r and d
    """

    n = 1

    n_chambers_table = np.zeros((r_max, r_max), dtype=int)

    for r in range(2, r_max + 1):
        # upper_bound, max_planes = my_upper_bound(n, r)
        for d in range(r):
            n_chambers_table[r - 1, d] = count_chambers(n, r, d, n_alphas)[0]
            print(f"r={r}, d={d}, n_chambers={n_chambers_table[r - 1, d]}")

    return n_chambers_table


def number_of_planes_fixed_n(n_fixed: int, r_max: int):
    """
    Count the number for all possible values of r,d fixing n=1
    Returns:
    --------
    n_chambers : np.ndarray
        Array of shape (r_max, r_max) containing the number of chambers for each r and d
    """

    n_planes_table = np.zeros((r_max, r_max), dtype=int)

    nps_d0 = []
    lower_bounds_d0 = []
    upper_bounds_d0 = []

    for r in range(2, r_max + 1):
        # upper_bound, max_planes = my_upper_bound(n, r)
        for d in range(r):
            n_planes_table[r - 1, d] = count_planes(n_fixed, r, d)
            print(
                f"n={n_fixed}, r={r}, d={d}, n_planes={n_planes_table[r - 1, d]}, bound={bound_planes(n_fixed, r)}"
            )
            if d == 0:
                nps_d0.append(n_planes_table[r - 1, d])
                lower_bounds_d0.append(bound_planes(n_fixed, r)[0])
                upper_bounds_d0.append(bound_planes(n_fixed, r)[1])

    # plot
    _, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(range(2, r_max + 1), np.log(nps_d0), label="n_planes")
    # ax.plot(range(2, r_max + 1), np.log(bounds_d0), label="bound")
    ax.plot(range(2, r_max + 1), np.log(lower_bounds_d0), label="lower_bound")
    ax.plot(range(2, r_max + 1), np.log(upper_bounds_d0), label="upper_bound")
    ax.set_xlabel("r")
    ax.set_ylabel("log(n_planes)")
    ax.legend(loc="upper left")
    ax.set_title(f"n={n_fixed}, r={r_max}, d=0")

    # plt.show()

    # Save plot
    plt.savefig(
        f"./images/number_of_planes_n{n_fixed}_r{r_max}_d0.png", bbox_inches="tight"
    )

    return n_planes_table


# ---------------------------------------------------------------------------------------------
# PLOTS
# plot_bombed_chamber_n3_r2(1000)
# fig, axes = plot_bombed_chamber_n1_r4(n_alphas=1000)

# # plt.show()

# for i, fig in enumerate(fig):
#     fig.savefig(f"./images/bombed_chamber_n1_r4_d{i}.png", bbox_inches="tight")
# ---------------------------------------------------------------------------------------------
# NUMBER OF CHAMBERS
# n, r = 4, 2
# for d in range(r):
#     print(f"n={n}, r={r}, d={d}")
#     count, chambers = count_chambers(n, r, d, 10000)
# print(count)
# print(chambers)

# generate_admissible_matrices(1, 4)

# start = perf_counter()
# n_chambers_table = number_of_chambers_fixed_n1(7, 10000)
# end = perf_counter()
# print(n_chambers_table)
# print(end - start, "seconds")

# ---------------------------------------------------------------------------------------------
# PLANES
# print("n=1, r=3, d=0 -> ", count_planes(n=1, r=3, d=0))
# print("n=1, r=3, d=1 -> ", count_planes(n=1, r=3, d=1))
# print("n=1, r=4, d=0 -> ", count_planes(n=1, r=4, d=0))
# print("n=1, r=4, d=1 -> ", count_planes(n=1, r=4, d=1))
# print("n=2, r=2, d=0 -> ", count_planes(n=2, r=2, d=0))
# print("n=2, r=2, d=1 -> ", count_planes(n=2, r=2, d=1))
# print("n=3, r=2, d=0 -> ", count_planes(n=3, r=2, d=0))
# print("n=3, r=2, d=1 -> ", count_planes(n=3, r=2, d=1))

# n_planes_table = number_of_planes_fixed_n(1, 16)
# n_planes_table = number_of_planes_fixed_n(2, 9)
# n_planes_table = number_of_planes_fixed_n(3, 7)
# n_planes_table = number_of_planes_fixed_n(4, 5)
# n_planes_table = number_of_planes_fixed_n(5, 5)
# print(n_planes_table)

# print(get_planes(1, 3, 0), bound_planes(1, 3))

print(calculate_M_vector(1, 3, 0, np.array([[0, 0.28571429, 0.85714286]])))
print(calculate_M_vector(1, 3, 0, np.array([[0, 0.42857143, 0.85714286]])))
print(calculate_M_vector(1, 3, 0, np.array([[0, 0.85714286, 0.85714286]])))

print(calculate_M_vector(1, 3, 0, np.array([[0, 1, 2]]) / 10))


# ---------------------------------------------------------------------------------------------
# n = 2
# r = 4
# matrices = generate_admissible_matrices(n, r)
# print("All")
# print(matrices.shape)
# # print(matrices)

# # for m in matrices:
# #     print(m[:, 1:].reshape(-1))

# eps_matrices = matrices[:, :, 1:].reshape(len(matrices), -1)

# print("Epsilons (Bad)")
# print(eps_matrices.shape)
# print(eps_matrices)

# # Find duplicates in the epsilons
# unique_epsilons, counts = np.unique(eps_matrices, axis=0, return_counts=True)
# print("Unique epsilons")
# print(unique_epsilons.shape)
# print("Valid epsilons")
# print(counts.sum())

# # print(unique_epsilons, unique_epsilons.sum(axis=1))
# for eps, count in zip(unique_epsilons, counts):
#     print(eps, count)

# n, m = n, r - 1

# s = 1
# for a in range(1, m + 1):
#     s += math.comb(m + 1, a) ** n - math.comb(m, a - 1) ** n

# print("ALEX: real =", unique_epsilons[0].shape[0], "max =", s)

# print("Invalid epsilons")
# # Convert rows of epsilons (binary digits) to decimal and find numbers missing from 0 to 2^(n*(r-1))-1
# numbers = np.array([int("".join(map(str, row)), 2) for row in eps_matrices])
# missing = np.setdiff1d(range(2 ** eps_matrices.shape[1]), numbers)
# missing = np.array(
#     [list(map(int, bin(i)[2:].zfill(eps_matrices.shape[1]))) for i in missing]
# )
# print(missing.shape)
# print(missing)

# Print repeated epsilons
# unique_epsilons = np.unique(eps_matrices, axis=0, return_counts=True)
# print("Repeated")
# print(unique_epsilons[0][unique_epsilons[1] > 1].shape)
# print(unique_epsilons[0][unique_epsilons[1] > 1])

# print("Unique")
# print(unique_epsilons[0][unique_epsilons[1] == 1].shape)
# print(unique_epsilons[0][unique_epsilons[1] == 1])

# NEXT: Plot
# n = 3; r = 2; d = {0, 1} > 5 camaras

# NEXT: 4d
# Plot proyectando (57 camaras?)

# OBJETIVO:
# - fix r #camaras vs n
# - fix n #camaras vs r
if __name__ == "__main__":
    import sys

    args = sys.argv[1:]

    if len(args) == 0:
        print("No arguments given")
    elif args[0] == "n_":
        n = int(args[1])
        r = int(args[2])
        for r_prime in range(1, r):
            print(f"r_prime={r_prime}")
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime):
                print(n_.flatten())
    elif args[0] == "planes":
        n = int(args[1])
        r = int(args[2])
        d = int(args[3])

        print(get_planes(n, r, d))
    elif args[0] == "S":
        n = int(args[1])
        r = int(args[2])
        print(calculate_S(n, r))
