# TODO: Optimize meshgrid search. Min number of points in each dimension???
# TODO: Implement chamber changer functions
# TODO: Create graphs of chambers

from random import random
from time import perf_counter
from matplotlib import pyplot as plt
import numpy as np
from number_of_admissible_n_analisys import calculate_S
import itertools
import math
import os

INT_DTYPE = np.int16
INT_BYTES = INT_DTYPE().itemsize

FLOAT_DTYPE = np.float64
FLOAT_BYTES = FLOAT_DTYPE().itemsize


def generate_random_alpha_matrices(n_alphas: int, n: int, r: int, make_epsilons=True):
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


def generate_random_alpha_chunks(
    n_alphas: int, n: int, r: int, chunk_size: int, make_epsilons=True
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
    assert 0 < n and 0 < r
    assert 0 < chunk_size <= n_alphas

    n_chunks = math.ceil(n_alphas / chunk_size)

    # Generate N-1 chunks
    for _ in range(n_chunks - 1):
        yield generate_random_alpha_matrices(chunk_size, n, r, make_epsilons)

    # Last chunk
    yield generate_random_alpha_matrices(
        n_alphas - (n_chunks - 1) * chunk_size, n, r, make_epsilons
    )


def generate_meshgrid_alpha_chunks(
    n_points: int, n: int, r: int, chunk_size: int = None
):
    """
    Get all points in the n*r-dimensional space that are uniformly distributed
    and satisfy the constraint that coord_ij <= coord_i(j+1) for all i,j.

    Density of meshgrid is 1/(n_points+1) in each dimension.

    Parameters
    ----------
    n_points : int
        Number of interior points in each dimension
    n : int
    r : int
    n_chunks : int
        Number of chunks to generate

    Returns
    -------
    Iterator[np.ndarray]
        Iterator of alpha matrices chunks of shape (chunk_size, n, r) containing the
        random alpha matrices.
    """

    A_nr = math.comb(n_points, r - 1) ** n  # Number of alpha matrices
    chunk_size = A_nr if chunk_size is None else chunk_size

    # Calculate the number of chunks
    n_chunks = math.ceil(A_nr / chunk_size)

    # Ordered lists of size r-1 choosing from [1, npoints]
    combinations = itertools.combinations(range(1, n_points + 1), r - 1)

    # Variations with repetition
    alpha_indexes = itertools.product(combinations, repeat=n)

    # FILL UP N-1 CHUNKS
    alpha_chunk = np.zeros((chunk_size, n, r), dtype=FLOAT_DTYPE)
    alpha_count = 0
    for _ in range((n_chunks - 1) * chunk_size):
        # Get the next alpha matrix
        alpha_index = next(alpha_indexes)

        # Convert to numpy array and normalize
        alphas = np.array(alpha_index) / (n_points + 1)

        # Add column of zeros to the left of the second dimension
        alphas = np.insert(alphas, 0, 0, axis=1)

        # Add the alpha matrix to the chunk
        alpha_chunk[alpha_count] = alphas

        alpha_count += 1

        # If the chunk is full, yield it and reset it
        if alpha_count == chunk_size:
            yield alpha_chunk
            alpha_count = 0
            alpha_chunk.fill(0)

    # FILL UP THE LAST CHUNK
    alpha_chunk = np.zeros((A_nr - (n_chunks - 1) * chunk_size, n, r))
    alpha_count = 0
    for alpha_index in alpha_indexes:
        # Convert to numpy array and normalize
        alphas = np.array(alpha_index) / (n_points + 1)

        # Add column of zeros to the left of the second dimension
        alphas = np.insert(alphas, 0, 0, axis=1)

        # Add the alpha matrix to the chunk
        alpha_chunk[alpha_count] = alphas

        alpha_count += 1

    yield alpha_chunk


def generate_admissible_matrices_fixed_r_prime_chunks(
    n: int, r: int, r_prime: int, chunk_size: int = None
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
    n_count = 0
    # Fill the admissible matrices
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


def calculate_M_fast_tensorized(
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

    Exceptions
    ----------
        May raise an exception if the parameters are not of the correct shape.
    """
    alpha_sum = np.sum(alphas, axis=(1, 2)).reshape((alphas.shape[0], 1))
    alpha_tdot_N = np.tensordot(alphas, N_chunk, axes=([1, 2], [1, 2]))

    return np.floor((r_prime * (d + alpha_sum) - r * alpha_tdot_N) / r).astype(
        INT_DTYPE
    )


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


def hash_M_vector(M: np.ndarray):
    """
    Calculate the hash of the M vector.

    Parameters
    ----------
    M : np.ndarray
        Array of shape (S, ) containing the M values for each alpha matrix and
        admissible matrix.

    Returns
    -------
    hash : bytes
        Hash of the M vector.
    """
    M_list = M.tolist()
    return str(M_list)  # return M.tobytes()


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
    # S = len(M_hash) // INT_BYTES
    # return np.frombuffer(M_hash, dtype=INT_DTYPE).reshape((S,))

    return np.array(eval(M_hash), dtype=INT_DTYPE)


def is_degenerate(M_vector_decimal: np.ndarray):
    """
    Check if the M vector is degenerate. That is, if some element is exactly
    an integer.

    Parameters
    ----------
    M_vector : np.ndarray
        Array of shape (S, ) containing the M values for each alpha matrix and
        admissible matrix.

    Returns
    -------
    is_degenerate : bool
        True if the M vector is degenerate, False otherwise.
    """
    # Use the close function to avoid floating point errors
    return np.any(np.isclose(M_vector_decimal, np.round(M_vector_decimal)))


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

    MAX_MEM_USAGE_PER_CHUNK_BYTES = 50_000_000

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


def get_meshgrid_points(n, r):
    """
    Return the number of neccesary points in each
    dimension of the meshgrid to find all chambers.
    """
    # return math.factorial(r)
    return n * r


def count_chambers_chunks_N_alphas(
    n: int,
    r: int,
    d: int,
    max_alpha_chunk_size: int = 1,
    max_N_chunk_size: int = 1,
):
    """
    Count the number of chambers for a given n, r, d and n_alphas

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    d : int
        Degree of the bundle
    max_alpha_chunk_size : int
        Maximum size of the chunks for the alpha matrices
    max_N_chunk_size : int
        Maximum size of the chunks for the admissible matrices

    Returns:
    --------
    n_chambers : int
        Number of chambers
    chambers : dict
        Dictionary containing the chambers. The keys are the M vectors hashes and the values
        are the alpha matrices belonging to each chamber.
    """
    # Parameters check
    assert n is not None and n > 0
    assert r is not None and r > 0
    assert d is not None and 0 <= d < r

    # Calculate the size of the M vector
    S = calculate_S(n, r)

    if S < 1:
        return 1, {}

    # Calculate the size of the alpha tensor
    n_points = get_meshgrid_points(n, r)
    n_alphas = math.comb(n_points, r - 1) ** n

    assert max_alpha_chunk_size is not None and 0 < max_alpha_chunk_size <= n_alphas
    assert max_N_chunk_size is not None and 0 < max_N_chunk_size <= S

    # print("Counting chambers with meshgrid...")
    # print("n:", n, ",r:", r, ",d:", d)
    # print("S:", S)
    # print("n_alphas:", n_alphas)

    # Initialize the dictionary of chambers
    chambers = {}

    # Generate all possible admissible matrices
    for alpha_chunk in generate_meshgrid_alpha_chunks(
        n_points, n, r, max_alpha_chunk_size
    ):
        # print(alpha_chunk)

        # Get the size of the chunk
        alpha_chunk_size = alpha_chunk.shape[0]

        # Initialize M chunk of alphas
        M_chunk = np.zeros((alpha_chunk_size, S), dtype=FLOAT_DTYPE)

        cum_chunks_size = 0
        for r_prime in range(1, r):
            for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
                n, r, r_prime, max_N_chunk_size
            ):
                # print(N_chunk)
                # Calculate the M chunk for the admissible matrices and the alpha matrices
                M_chunk_chunk = calculate_M_fast_tensorized_decimal(
                    r, alpha_chunk, d, N_chunk, r_prime
                )

                # Get the size of the chunk
                N_chunk_size = M_chunk_chunk.shape[1]

                # Add the M values to the M matrix
                M_chunk[
                    :, cum_chunks_size : cum_chunks_size + N_chunk_size
                ] = M_chunk_chunk

                # Add the size of the chunk to the cumulative size
                cum_chunks_size += N_chunk_size

        # print("M_chunk:")
        # print(M_chunk)

        # Add the unique non-degenerate M vectors hash to the chambers dictionary
        for i, m_dec in enumerate(M_chunk):
            if not is_degenerate(m_dec):
                m_vector = np.floor(m_dec).astype(INT_DTYPE)
                # print(m_vector)
                m_hash = hash_M_vector(m_vector)
                chambers[m_hash] = alpha_chunk[i].copy()

    return len(chambers), chambers


def min_bound_chambers_chunks_N_alphas(
    n: int,
    r: int,
    d: int,
    n_alphas: int = 1000,
    max_alpha_chunk_size: int = 1,
    max_N_chunk_size: int = 1,
):
    """
    Count the number of chambers for a given n, r, d and n_alphas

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
    alphas_chunks : int
        Number of chunks to generate for the alpha matrices
    N_chunks : int
        Maximum size of the chunks for the admissible matrices

    Returns:
    --------
    n_chambers : int
        Number of chambers
    chambers : dict
        Dictionary containing the chambers. The keys are the M vectors hashes and the values
        are the alpha matrices belonging to each chamber.
    """
    # Parameters check
    assert n is not None and n > 0
    assert r is not None and r > 0
    assert d is not None and 0 <= d < r

    # Calculate the size of the M vector
    S = calculate_S(n, r)

    if S == 0:
        return 1, {}

    assert n_alphas is not None and 0 < n_alphas
    assert max_alpha_chunk_size is not None and 0 < max_alpha_chunk_size <= n_alphas
    assert max_N_chunk_size is not None and 0 < max_N_chunk_size <= S

    # Initialize the dictionary of chambers
    chambers = {}

    # Generate all possible admissible matrices
    for alpha_chunk in generate_random_alpha_chunks(
        n_alphas, n, r, max_alpha_chunk_size
    ):
        # Get the size of the chunk
        alpha_chunk_size = alpha_chunk.shape[0]

        # Initialize M chunk of alphas
        M_chunk = np.zeros((alpha_chunk_size, S), dtype=FLOAT_DTYPE)

        cum_chunks_size = 0
        for r_prime in range(1, r):
            for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
                n, r, r_prime, max_N_chunk_size
            ):
                # Calculate the M chunk for the admissible matrices and the alpha matrices
                M_chunk_chunk = calculate_M_fast_tensorized_decimal(
                    r, alpha_chunk, d, N_chunk, r_prime
                )

                # Get the size of the chunk
                N_chunk_size = M_chunk_chunk.shape[1]

                # Add the M values to the M matrix
                M_chunk[
                    :, cum_chunks_size : cum_chunks_size + N_chunk_size
                ] = M_chunk_chunk

                # Add the size of the chunk to the cumulative size
                cum_chunks_size += N_chunk_size

        # Add the unique non-degenerate M vectors hash to the chambers dictionary
        for i, m_dec in enumerate(M_chunk):
            if not is_degenerate(m_dec):
                m_vector = np.floor(m_dec).astype(INT_DTYPE)
                m_hash = hash_M_vector(m_vector)
                if m_hash not in chambers:
                    chambers[m_hash] = {
                        "representative": alpha_chunk[i].copy(),
                        "count": 1,
                    }
                else:
                    chambers[m_hash]["count"] += 1

    return len(chambers), chambers


def min_bound_chambers(
    max_n: int,
    max_r: int,
    n_alphas: int = None,
    out_file="min_chambers.csv",
):
    """
    For each n, r, d bomb chamber to find the minimum number of chambers.
    Write the results to a csv file.

    Parameters
    ----------
    max_n : int
        Maximum number of points
    max_r : int
        Maximum rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate
    out_file : str
        Output file name

    Returns
    -------
    None
    """
    # Check parameters
    assert max_n is not None and max_n > 0
    assert max_r is not None and max_r > 0
    assert n_alphas is not None and 0 < n_alphas

    # Check if data folder exists
    if not os.path.exists("data"):
        os.makedirs("data")

    out_path = "./data/" + out_file

    # Create the output file
    with open(out_path, "w") as f:
        f.write("n,r,n_chambers,time\n")

    # For each n, r, d bomb chamber to find the minimum number of chambers
    total_time = 0
    with open(out_path, "a") as f:
        for n in range(1, max_n + 1):
            for r in range(2, max_r + 1):
                found_chambers = []
                volume_chambers = []
                start = perf_counter()
                for d in range(r):
                    max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(
                        n, r, n_alphas
                    )

                    n_chambers, chambers = min_bound_chambers_chunks_N_alphas(
                        n, r, d, n_alphas, max_alpha_chunk_size, max_N_chunk_size
                    )
                    found_chambers.append(n_chambers)
                    vols = [
                        chambers[chamber]["count"] / n_alphas for chamber in chambers
                    ]
                    max_vol = max(vols)
                    vols = [vol / max_vol for vol in vols]
                    volume_chambers.append(vols)
                elapsed_time = perf_counter() - start

                # Write the results to the output file
                f.write(f"{n},{r},{found_chambers},{elapsed_time:.2f}\n")

                print(
                    f"n: {n}, r: {r}, n_chambers: {found_chambers}, time: {elapsed_time:.2f} s"
                )
                # print(f"Volume chambers: {volume_chambers[-1]}")

                plt.plot(
                    volume_chambers[-1],
                    [
                        0.5 + (2 * random() - 1) / 4
                        for _ in range(len(volume_chambers[-1]))
                    ],
                    "o",
                )
                plt.title(f"n: {n}, r: {r}")
                plt.xlabel("Relative Volume")
                plt.ylabel("Chambers")
                # x axis between 0 and 1
                plt.xlim(0, 1)
                plt.ylim(0, 1)
                plt.show()
                total_time += elapsed_time

    print(f"Total time: {total_time:.2f} s")


def min_bound_chambers_fixed_n(
    n: int,
    rs: list[int],
    n_alphas: int = None,
    out_file="min_chambers.csv",
):
    """
    For each n, r, d bomb chamber to find the minimum number of chambers.
    Write the results to a csv file.

    Parameters
    ----------
    max_n : int
        Maximum number of points
    max_r : int
        Maximum rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate
    out_file : str
        Output file name

    Returns
    -------
    None
    """
    # Check parameters
    assert n is not None and n > 0
    assert rs is not None and len(rs) > 0 and all(r > 0 for r in rs)
    assert n_alphas is not None and 0 < n_alphas

    # Check if data folder exists
    if not os.path.exists("data"):
        os.makedirs("data")

    out_path = "./data/" + out_file

    # Create the output file
    with open(out_path, "w") as f:
        f.write("n,r,n_chambers_per_d,time\n")

    # For each n, r, d bomb chamber to find the minimum number of chambers
    total_time = 0
    with open(out_path, "a") as f:
        for r in rs:
            found_chambers = []
            start = perf_counter()
            for d in range(r):
                max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(
                    n, r, n_alphas
                )

                n_chambers, _ = min_bound_chambers_chunks_N_alphas(
                    n, r, d, n_alphas, max_alpha_chunk_size, max_N_chunk_size
                )

                found_chambers.append(n_chambers)

            elapsed_time = perf_counter() - start

            # Write the results to the output file
            f.write(f"{n},{r},{found_chambers},{elapsed_time:.2f}\n")

            print(
                f"n: {n}, r: {r}, n_chambers: {found_chambers}, time: {elapsed_time:.2f} s"
            )

            total_time += elapsed_time

    print(f"Total time: {total_time:.2f} s")


if __name__ == "__main__":
    # ------------------------
    # MIN BOUND CHAMBERS TESTS
    # ------------------------
    max_n, max_r = 4, 4
    n_alphas = 100000
    min_bound_chambers(
        max_n,
        max_r,
        n_alphas,
        f"min_chambers_max_n_{max_n}_max_r_{max_r}_n_alphas_{n_alphas}.csv",
    )

    # n, rs, n_alphas = 2, range(2, 5), 100000
    # min_bound_chambers_fixed_n(
    #     n=n,
    #     rs=rs,
    #     n_alphas=n_alphas,
    #     out_file=f"min_chambers_fixed_n_{n}.csv",
    # )

    # n_chambers, _ = min_bound_chambers_chunks_N_alphas(
    #     n=4, r=3, d=0, n_alphas=10000000, alpha_chunks=10000, N_chunk_size=100000
    # )  # min 3901532 camaras

    # print(n_chambers)

    # ------------------------
    # CHAMBERS COUNT TESTS
    # ------------------------
    # n, r, d = 2, 4, 0
    # n_alphas = math.comb(get_meshgrid_points(n, r), r - 1) ** n
    # alpha_chunk_size, N_chunk_size = get_efficient_chunk_sizes(n, r, n_alphas)
    # print("alpha_chunk_size:", alpha_chunk_size)
    # print("N_chunk_size:", N_chunk_size)
    # print("n_alphas:", n_alphas)
    # print("S:", calculate_S(n, r))
    # n_chambers, chambers = count_chambers_chunks_N_alphas(
    #     n=n,
    #     r=r,
    #     d=d,
    #     max_alpha_chunk_size=alpha_chunk_size,
    #     max_N_chunk_size=N_chunk_size,
    # )
    # print("n_chambers:", n_chambers)
