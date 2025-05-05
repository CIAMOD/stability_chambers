import os
from time import perf_counter
import numpy as np
import itertools
import math

import pandas as pd

INT_DTYPE = np.int16
INT_BYTES = INT_DTYPE().itemsize

FLOAT_DTYPE = np.float64
FLOAT_BYTES = FLOAT_DTYPE().itemsize


# montecarlo, utils
def calculate_S(n, r, add_trivial_cases=False):
    """
    Calculates S(n,r) for a given n and r.
    S(n, r) = sum_{r'=1}^r-1 nchoosek(r, r')^n
    """

    S = 0
    r_choose_rp_pow_n = 1

    for r_prime in range(1, r):
        # Separate multiplication and division to avoid rounding errors
        r_choose_rp_pow_n *= (r - r_prime + 1) ** n
        r_choose_rp_pow_n /= r_prime**n
        S += r_choose_rp_pow_n

    # Add trivial cases r' = 0 and r' = r
    if add_trivial_cases:
        S += 2

    return int(S)


# utils
def get_random_alpha_matrices(n_alphas: int, n: int, r: int, make_epsilons=True):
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


# montecarlo, utils
def generate_random_alpha_chunks(
    n_alphas: int, n: int, r: int, chunk_size: int, make_epsilons: bool = True
):
    """
    Generate n_alphas random alpha matrices in chunks to avoid memory overflow.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate
    n_chunks : int
        Number of chunks to generate

    Returns
    -------
    Iterator[np.ndarray]
        Iterator of alpha matrices chunks of shape (chunk_size, n, r) containing the
        random alpha matrices.
    """

    assert 0 < n_alphas
    assert 0 < n and 1 < r
    assert 0 < chunk_size <= n_alphas

    n_chunks = math.ceil(n_alphas / chunk_size)

    # Generate N-1 chunks
    for _ in range(n_chunks - 1):
        yield get_random_alpha_matrices(chunk_size, n, r, make_epsilons)

    # Last chunk
    yield get_random_alpha_matrices(
        n_alphas - (n_chunks - 1) * chunk_size, n, r, make_epsilons
    )


# utils
def generate_admissible_matrices_fixed_r_prime(
    n: int, r: int, r_prime: int, remove_even_symetry: bool = False
):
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

    N = math.comb(r, r_prime) ** n

    # Fill the admissible matrices
    for i, variation in enumerate(variations):
        if remove_even_symetry and r == 2 * r_prime and i >= N // 2:
            return
        # Generate the admissible matrix from the variation
        n_ = np.zeros((n, r), dtype=int)
        for i in range(n):
            for j in variation[i]:
                n_[i, j] = 1

        # Yield the admissible matrix
        yield n_


# montecarlo
def get_efficient_chunk_sizes(n, r, n_alphas):
    """
    Find the number of alpha and N chunks that maximaze the memory usage
    and minimize the time.
    Returns
    -------
    tuple:
        alpha_chunk_size : int
        N_chunk_size : int
    """
    # Maximum memory usage of a M_chunk (M vectors for a given chunk of alpha matrices)
    MAX_MEM_USAGE_TOTAL_BYTES = 500_000_000

    S = calculate_S(n, r)

    if S == 0:
        return 1, 1

    # Check if single M vector exceeds the memory capacity
    assert (
        S * FLOAT_BYTES <= MAX_MEM_USAGE_TOTAL_BYTES
    ), f"A single M vector exceeds the memory capacity: {(S * FLOAT_BYTES) // 1000000} > {MAX_MEM_USAGE_TOTAL_BYTES//1000000} MB"

    MAX_MEM_USAGE_PER_CHUNK_BYTES = 100_000_000

    # Fill a chunk with 100Mb resembling a square matrix as much as possible.
    x = math.floor(math.sqrt(MAX_MEM_USAGE_PER_CHUNK_BYTES / FLOAT_BYTES))
    if x > min(n_alphas, S):
        x = min(n_alphas, S)

        mem_usage_square_bytes = x**2 * FLOAT_BYTES
        free_mem_usage_bytes = MAX_MEM_USAGE_PER_CHUNK_BYTES - mem_usage_square_bytes

        if x == n_alphas:
            alpha_chunk_size = x
            extra_size = min(
                S - x,
                math.floor(free_mem_usage_bytes / (x * FLOAT_BYTES)),
            )
            N_chunk_size = x + extra_size
            return alpha_chunk_size, N_chunk_size
        else:
            N_chunk_size = x
            extra_size = min(
                n_alphas - x,
                math.floor(free_mem_usage_bytes / (N_chunk_size * FLOAT_BYTES)),
            )
            alpha_chunk_size = x + extra_size
            return alpha_chunk_size, N_chunk_size
    else:
        return x, x


# graphs
def get_efficient_N_chunk_size(n, r, n_alphas):
    """
    Find the number of N chunks that maximaze the memory usage
    and minimize the time.
    Returns
    -------
    N_chunk_size : int
    """
    # Maximum memory usage of a M_chunk (M vectors for a given chunk of alpha matrices)
    MAX_MEM_USAGE_TOTAL_BYTES = 500_000_000

    S = calculate_S(n, r)

    mem_usage = n_alphas * S * FLOAT_BYTES

    if mem_usage <= MAX_MEM_USAGE_TOTAL_BYTES:
        return S
    else:
        return math.floor(MAX_MEM_USAGE_TOTAL_BYTES / (n_alphas * FLOAT_BYTES))


# montecarlo, utils
def generate_admissible_matrices_fixed_r_prime_chunks(
    n: int, r: int, r_prime: int, chunk_size: int
):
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
        A chunk of admissible matrices of shape (S_rp_chunk, n, r) that do not
        exceed the maximum memory usage in MB.
    """
    S_rp = math.comb(r, r_prime) ** n  # Number of admissible matrices with fixed r'

    # Calculate the number of chunks
    n_chunks = math.ceil(S_rp / chunk_size)

    # Generate all r choose r' combinations
    combs = itertools.combinations(range(r), r_prime)

    # Generate all possible variations with repetitions of the combinations
    variations = itertools.product(combs, repeat=n)

    # FILL UP N-1 CHUNKS
    N_chunk = np.zeros((chunk_size, n, r), dtype=INT_DTYPE)

    # Fill the admissible matrices
    n_count = 0
    for _ in range((n_chunks - 1) * chunk_size):
        # Get the next variation
        variation = next(variations)

        # Generate the admissible matrix from the variation
        for i in range(n):
            for j in variation[i]:
                N_chunk[n_count, i, j] = 1

        n_count += 1

        # If the chunk is full, yield it and reset it
        if n_count == chunk_size:
            yield N_chunk
            n_count = 0
            N_chunk.fill(0)

    # FILL UP THE LAST CHUNK
    last_chunk_size = S_rp - (n_chunks - 1) * chunk_size
    N_chunk = np.zeros((last_chunk_size, n, r), dtype=INT_DTYPE)
    n_count = 0
    for variation in variations:
        # Generate the admissible matrix from the variation
        for i in range(n):
            for j in variation[i]:
                N_chunk[n_count, i, j] = 1

        n_count += 1

    yield N_chunk


# montecarlo, utils
def calculate_M_fast_tensorized_decimal(
    r: int, alphas: np.ndarray, d: int, N_chunk: np.ndarray, r_prime: int
):
    """
    Calculate M(r, alpha, d, n_) faster by avoiding checks and unnecessary calculations.
    Tensorized.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alphas : np.ndarray
        Weight system tensor of shape (n_alphas, n, r)
    d : int
        Degree of the bundle
    N_hats : np.ndarray
        Admissible matrices tensor of shape (S_rp_chunk, n, r)
    r_prime : int
        Sum of any row of n_

    Returns
    -------
    M : np.ndarray
        Array of shape (n_alphas, S_rp_chunk) containing the M values for each
        alpha matrix and admissible matrix.
    """
    alpha_sum = np.sum(alphas, axis=(1, 2)).reshape((alphas.shape[0], 1))
    alpha_tdot_N = np.tensordot(alphas, N_chunk, axes=([1, 2], [1, 2]))

    return (r_prime * (d + alpha_sum) - r * alpha_tdot_N) / r


# graphs
def calculate_M_vector(alphas: np.ndarray, d: int, max_N_chunk_size: int = None):
    """
    Calculate the M vector for the given alpha matrices.

    Parameters
    ----------
    alpha : np.ndarray
        Weight system tensor of shape (n_alphas, n, r)
    d : int
        Degree of the bundle

    Returns
    -------
    M : np.ndarray
        Array of shape (n_alphas, S) containing the M values for each alpha matrix and
    """

    max_N_chunk_size = max_N_chunk_size or 1000

    # Add batch dimension to alpha
    if len(alphas.shape) == 2:
        alphas = np.expand_dims(alphas, axis=0)

    n_alphas, n, r = alphas.shape

    # Create empty M vector
    S = calculate_S(n, r)
    M = np.zeros((n_alphas, S), dtype=INT_DTYPE)

    index = 0
    for r_prime in range(1, r):
        for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
            n, r, r_prime, max_N_chunk_size
        ):
            N_chunk_size = N_chunk.shape[0]
            M[:, index : index + N_chunk_size] = np.floor(
                calculate_M_fast_tensorized_decimal(
                    r, alphas, d, N_chunk, r_prime
                ).squeeze()
            )
            index += N_chunk_size
    return M


# graphs, montcarlo
def unhash_M_vector(M_hash: bytes):
    """
    Calculate the M vector from its hash.

    Parameters
    ----------
    M_hash : bytes
        Hash of the M vector.

    Returns
    -------
    M : np.ndarray
        Array of shape (S, ) containing the M values for each alpha matrix and
        admissible matrix.
    """
    return np.frombuffer(M_hash, dtype=INT_DTYPE).reshape(-1)


# graphs
def unhash_alpha_matrix(alpha_hash: bytes, n: int, r: int):
    """
    Calculate the alpha matrix from its hash.

    Parameters
    ----------
    alpha_hash : bytes
        Hash of the alpha matrix.

    Returns
    -------
    alpha : np.ndarray
        Array of shape (n, r) containing the alpha matrix.
    """
    return np.frombuffer(alpha_hash, dtype=FLOAT_DTYPE).reshape((n, r))


# utils
def get_plane_intercept_bounds(v: np.ndarray):
    """
    Bounds for intersecting with the simplex. Closed interval [l(n_), u(n_)].
    For each row, get the interval of possible intercepts with the simplex, then add them all up.

    0<e_1<e_2<...<e_r<1

    the plane coefficients are either r' (positive) or r' - r (negative)

    thus, the minimum value they will reach will happen when negative coefficients are at the end.
    There can be a few positive if there are more negatives after that. Thats why we do a cum sum from the end,
    and then we get the minimum value. Same for the maximum value. We add a column of zeros since the minimum value
    can be 0 and tha maximum is also 0 at least.

    This gets the tightest bounds for one row. Then we add all the rows up to get the bounds for the whole plane.

    """
    # Reverse v in dim 1
    v = v[:, ::-1]
    # Cumsom along dim 1
    cumsums = np.cumsum(v, axis=1)
    # Add column of zeros
    cumsums = np.hstack((np.zeros_like(cumsums[:, :1]), cumsums))
    # Get the lower and upper bounds
    lower_bound = cumsums.min(axis=1).sum()
    upper_bound = cumsums.max(axis=1).sum()

    return lower_bound, upper_bound


# tree
def get_planes(n: int, r: int, d: int, use_epsilons=False):
    """
    Find all planes that intersect with the simplex.
    a_11*e_11 + a_12*e_12 + ... + a_nr*e_nr = intercept

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    # print(f"n={n}, r={r}, d={d}")
    planes = []
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        # print(f"r_prime={r_prime}")
        new_planes = []
        for n_ in generate_admissible_matrices_fixed_r_prime(
            n, r, r_prime, True  # Remove even symetry
        ):
            if use_epsilons:
                n_ = n_[:, 1:]

            # Normal vector
            v = r_prime - r * n_.flatten()

            lower2, upper2 = get_plane_intercept_bounds(r_prime - r * n_)

            ks2 = [
                kp for kp in range(lower2 + 1, upper2) if (kp + r_prime * d) % r == 0
            ]

            if len(ks2) > 0:
                new_planes.append((v, ks2))

        planes += new_planes

    return planes


# utils
def count_planes(n: int, r: int, verbose=False):
    """
    Count all planes that intersect with the simplex.

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    if verbose:
        print(f"Counting planes for n={n}, r={r}")

    start = perf_counter()

    U_k, L_k = [0] * r, [0] * r
    n_planes = 0
    tsl, tsu = 0, 0
    u_dict = {}
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        # for r_prime in range(3, 4):
        # print(f"r_prime={r_prime}")
        sl = 0
        su = 0
        U_rp_k, L_rp_k = [0] * r, [0] * r
        U_rp_k_dict = [dict() for _ in range(r)]
        n_planes_rp = 0
        for n_ in generate_admissible_matrices_fixed_r_prime(
            n, r, r_prime, False  # Remove even symetry
        ):
            orig_n_ = n_
            n_ = n_[:, 1:]
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            if verbose:
                print(r_prime - r * n_)
                print(f"lower = {lower-1}\tupper = {upper+1}\ts = {upper-lower}")
            u_dict[upper + 1] = u_dict.get(upper + 1, 0) + 1
            first_k = r * ((lower - 1) // r + 1)  # First multiple of r >= lower
            n_planes += max(0, (upper - first_k) // r + 1)  # multiples of r in interval
            L_k[(lower - 1) % r] += 1
            U_k[(upper - 1) % r] += 1
            sl += lower - 1
            su += upper + 1
            L_rp_k[(lower - 1) % r] += 1
            U_rp_k[(upper + 1) % r] += 1
            n_planes_rp += max(0, (upper - first_k) // r + 1)
            # U_rp_k_dict[(upper + 1) % r][(upper + 1)] = (
            #     U_rp_k_dict[(upper + 1) % r].get((upper + 1), 0) + 1
            # )
            U_rp_k_dict[(upper + 1) % r][upper + 1] = U_rp_k_dict[(upper + 1) % r].get(
                upper + 1, []
            ) + [list(r_prime - r * orig_n_[0])]

        if verbose:
            # print(f"U_rp={r_prime}_k:", U_rp_k, "(Sum:", sum(U_rp_k), ")")
            # print(f"U_rp={r_prime}_k:", U_rp_k_dict)
            # for k in range(r):
            #     print(f"  k={k}")
            #     for key, value in sorted(U_rp_k_dict[k].items()):
            #         print(f"      {key}: ")
            #         for v in value:
            #             print(f"          {v}")

            U_rp_k = {k: sum(U_rp_k_dict[k].values(), []) for k in range(r)}
            # for k in range(r):
            #     print(f"  k={k}")
            #     for v in U_rp_k[k]:
            #         print(f"      {v}")

        # assert all(
        #     L_rp_k[i] == U_rp_k[i] for i in range(r)
        # ), f"Lower and upper bounds are not equal! {L_rp_k} != {U_rp_k} for r_prime={r_prime}"

        # print("sl = ", sl, "\tsu = ", su, "\tss = ", su - sl)
        # print(f"{r=}, {su=}")
        tsl += sl
        tsu += su
        # print(f"sl = {sl}\tsu = {su}\tss = {su-sl}")

        # print(f"Number of planes: {n_planes_rp}")
    # print(f"U_dict: {sorted(u_dict.items())}")

    # print(f"tsl = {tsl}\ttsu = {tsu}\tts = {tsu-tsl}")
    # print(f"Total number of planes: {n_planes}")

    # Latex: \sum_{n_} max(0, \frac{upper - r * ceil(\frac{lower}{r})}{r} + 1)

    # if verbose:
    # print(f"Found {n_planes} planes in {perf_counter() - start:.2f} seconds")
    # print(f"L_k:", L_k, "(Sum:", sum(L_k), ")")
    # print(f"U_k:", U_k, "(Sum:", sum(U_k), ")")
    # print(f"Total number of n_:", calculate_S(n, r))

    return n_planes


def count_planes_efficient(n: int, r: int, verbose=False):
    """
    Count all planes that intersect with the simplex.

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    if verbose:
        print(f"Counting planes for n={n}, r={r}")

    n_planes = 0
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        if verbose:
            print(f"r_prime={r_prime}")
        n_planes_rp = 0
        diffs = {}
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, True):
            n_ = n_[:, 1:]
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            print(f"lower = {lower+1}\tupper = {upper-1}\ts = {upper-lower-2}")
            diffs[upper - lower - 2] = diffs.get(upper - lower - 2, 0) + 1
            mr2 = math.floor((upper - 1) / r) - math.ceil((lower + 1) / r) + 1
            print(mr2, math.floor((upper - 1) / r), math.ceil((lower + 1) / r))
            n_planes_rp += mr2
            # assert mr1 == mr2, f"mr1 = {mr1}, mr2 = {mr2}"

        print(f"Diffs: {diffs}")
        print(f"Number of planes: {n_planes_rp}")

        n_planes += n_planes_rp

    if verbose:
        print(f"Total number of planes: {n_planes}")

    return n_planes


def S_r_rp(r: int, rp: int):
    """
    For each n_, get the intercept bounds and sum them up. Return the difference
    between sum l_n_ and sum u_n_.
    """

    S = 0
    for n_ in generate_admissible_matrices_fixed_r_prime(1, r, rp, False):
        lower, upper = get_plane_intercept_bounds(rp - r * n_)
        S += upper - lower + 2

    return S


# utils
def check_shifted_list(list1, list2):
    if len(list1) != len(list2):
        return -1
    for i in range(len(list1)):
        if list1 == list2:
            return i
        list2 = list2[1:] + [list2[0]]
    return -1


def count_bounds_mod_r_n1(max_r: int, verbose=False):
    """
    Count all planes that intersect with the simplex.

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    n = 1
    last_r = 1
    # Check if file exists
    if f"bounds_mod_r_n1.csv" in os.listdir("data"):
        data = pd.read_csv(
            f"data/bounds_mod_r_n1.csv", quotechar='"', skipinitialspace=True
        )
        if data["r"].max() >= max_r:
            print("Data already computed!")
            return
        else:
            last_r = data["r"].max()
    else:
        # Create a new file in data folder
        with open(f"data/bounds_mod_r_n1.csv", "w") as file:
            file.write("r, L_k, U_k, S/r, S\n")

    for r in range(last_r + 1, max_r + 1):
        if verbose:
            print(f"Counting bounds for n={n}, r={r}")

        U_k, L_k = [0] * r, [0] * r
        for r_prime in range(1, r):
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                L_k[lower % r] += 1
                U_k[upper % r] += 1

        S = calculate_S(n, r)

        with open(f"data/bounds_mod_r_n1.csv", "a") as file:
            file.write(f"""{r}, "{L_k}", "{U_k}", {S//r}, {S}\n""")

        if verbose:
            print(f"L_k:", L_k)
            print(f"U_k:", U_k)
            print(f"S/r:", S // r)
            print(f"S:", S)


def count_bounds_mod_r_n1_rp(max_r: int, verbose=False):
    """ """
    n = 1
    last_r = 1
    # Check if file exists
    if f"bounds_mod_r_n1_rp.txt" in os.listdir("data"):
        lines = open(f"data/bounds_mod_r_n1_rp.txt", "r").readlines()
        last_line = lines.pop()
        while "r=" not in last_line:
            last_line = lines.pop()
        last_r = int(last_line.split(",")[0].split("=")[1])
        last_rp = int(last_line.split(",")[1].split("=")[1])
        assert last_rp == last_r - 1, "Last r' is not last r - 1! File is corrupted!"
        if last_r >= max_r:
            print("Data already computed!")
            return
    else:
        # Create a new empty file in data folder
        with open(f"data/bounds_mod_r_n1_rp.txt", "w") as file:
            file.write("Bounds for n=1\n")

    U_r_rp_k, L_r_rp_k = {}, {}
    for r in range(last_r + 1, max_r + 1):
        if verbose:
            print(f"Counting bounds for n={n}, r={r}")

        U_r_rp_k[r], L_r_rp_k[r] = {}, {}
        for r_prime in range(1, r):
            U_r_rp_k[r][r_prime], L_r_rp_k[r][r_prime] = [0] * r, [0] * r
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                lower, upper = lower - 1, upper + 1  # Open interval
                L_r_rp_k[r][r_prime][lower % r] += 1
                U_r_rp_k[r][r_prime][upper % r] += 1

            # Assert my calculations
            for k in range(r):
                gcd_r_rp = math.gcd(r_prime, r)
                r_choose_rp = math.comb(r, r_prime)
                if gcd_r_rp == 1:
                    assert L_r_rp_k[r][r_prime][k] == r_choose_rp / r
                    assert U_r_rp_k[r][r_prime][k] == r_choose_rp / r
                else:
                    assert L_r_rp_k[r][r_prime][k] == (
                        r_choose_rp / r * gcd_r_rp if k % gcd_r_rp == 0 else 0
                    )
                    assert U_r_rp_k[r][r_prime][k] == (
                        r_choose_rp / r * gcd_r_rp if k % gcd_r_rp == 0 else 0
                    )

        with open(f"data/bounds_mod_r_n1_rp.txt", "a") as file:
            for r_prime in range(1, r):
                file.write(f"r={r}, r_prime={r_prime}\n")
                file.write(f"L_k: {L_r_rp_k[r][r_prime]}\n")
                file.write(f"U_k: {U_r_rp_k[r][r_prime]}\n")
                file.write(
                    f"Shifts: {check_shifted_list(L_r_rp_k[r][r_prime], U_r_rp_k[r][r_prime])}\n"
                )

        if verbose:
            for r_prime in range(1, r):
                print(f"r={r}, r_prime={r_prime}")
                print(f"L_k:", L_r_rp_k[r][r_prime])
                print(f"U_k:", U_r_rp_k[r][r_prime])
                print(
                    f"Shifts: {check_shifted_list(L_r_rp_k[r][r_prime], U_r_rp_k[r][r_prime])}"
                )


def print_pyramid(data):
    for entry in data:
        # Convert numbers to strings
        row = [str(num) for num in entry]

        # Create centered row
        print(" ".join(row).center(80))


def count_ranges_n1(max_r: int, verbose=False):
    """ """
    n = 1
    data = []

    for r in range(2, max_r + 1):
        # for r in range(20, 30):
        if verbose:
            print(f"Counting ranges for n={n}, r={r}")

        R_rp = [0] * (r - 1)
        L_k, U_k = [0] * r, [0] * r
        for r_prime in range(1, r):
            R = 0
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                lower, upper = lower - 1, upper + 1  # Open interval
                R += upper - lower
                L_k[lower % r] += 1
                U_k[upper % r] += 1
            gcd_r_rp = math.gcd(r, r_prime)
            # r_choose_rp = math.comb(r + r_prime - 1, r_prime)
            r_choose_rp = math.comb(r, r_prime)
            r_choose_gcd = math.comb(r, gcd_r_rp)
            gcd_r_R = math.gcd(R, r)
            # R_rp[r_prime - 1] = R / r_choose_rp * (r - 1) * (r - 2)
            # R_rp[r_prime - 1] = R / (r * (r - 1))
            # R_rp[r_prime - 1] = R / (r * (r - r_prime))
            # R_rp[r_prime - 1] = R // 2 - r_prime * math.comb(r, r_prime + 1)
            # R_rp[r_prime - 1] = R - math.comb(r, r_prime) * gcd_r_rp
            R_rp[r_prime - 1] = R // 2

        with open(f"data/bounds_mod_r_n1.csv", "a") as file:
            file.write(f"r={r}, R_rp={R_rp}\n")

        if verbose:
            # R_rp2 = [r_rp_ * math.gcd(r, 2) // r for r_rp_ in R_rp]
            # print(f"R_rp={R_rp2}, gcd={math.gcd(*R_rp)}")
            # data.append(R_rp2)
            print(f"R_rp={R_rp}, gcd={math.gcd(*R_rp)}")
            # print(f"L_k:", L_k)
            # print(f"U_k:", U_k)
    print_pyramid(data)


if __name__ == "__main__":
    # bounds = get_plane_intercept_bounds(np.array([[-1], [-1], [1]]))
    # print(bounds)

    # n, r, d = 1, 4, 0
    # planes = get_planes(n, r, d, use_epsilons=True)
    # print(len(planes))
    # for plane in planes:
    #     print(plane)

    # for r in range(2, 20):
    #     print("r", r)
    #     count_planes(n=3, r=r, verbose=False)

    # count_bounds_mod_r_n1_rp(25, verbose=True)
    # count_ranges_n1(20, verbose=True)

    for n in range(1, 5):
        print(f"n={n}: {[count_planes_efficient(n, r,True) for r in range(2, 5)]}")

    # n_planes = count_planes_efficient(1, 2, verbose=True)
    # print(n_planes)
