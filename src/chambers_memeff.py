# TODO: Optimize code to bomb chambers faster
# TODO: Make deterministic chamber finder
# TODO: Implement chamber changer functions
# TODO: Create graphs of chambers

from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
from number_of_admissible_n_analisys import calculate_S
import itertools
import math
import os
import sys
import cProfile
import memory_profiler
import gc

INT_DTYPE = np.int32
INT_BYTES = INT_DTYPE().itemsize

FLOAT_DTYPE = np.float64
FLOAT_BYTES = FLOAT_DTYPE().itemsize


def generate_random_alpha_matrices(
    n_alphas: int, n: int, r: int, alphas_out: np.ndarray, make_epsilons=True
):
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
    make_epsilons : bool
        If True, the first column of each alpha matrix is 0.
    alphas_out : np.ndarray
        Array of shape (n_alphas, n, r) to store the random alpha matrices.

    Returns
    -------
    alphas : np.ndarray
        Array of shape (n_alphas, n, r) containing the random alpha matrices.
    """

    # Fill alphas with random numbers between [0, 1) without allocating new memory
    # alphas = np.random.uniform(size=(n_alphas, n, r))
    for i in range(n_alphas):
        for j in range(n):
            for k in range(r):
                alphas_out[i, j, k] = np.random.uniform()

    if make_epsilons:
        alphas_out[:, :, 0] = 0

    # sort the alpha matrices withouth allocating new memory
    alphas_out.sort(axis=2)

    return alphas_out


def generate_random_alpha_chunks(
    n_alphas: int, n: int, r: int, n_chunks: int = None, make_epsilons=True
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

    # Chunk size required
    chunk_size = n_alphas // n_chunks
    last_chunk_size = n_alphas - (n_chunks - 1) * chunk_size

    # Generate the required number of chunks except the last one
    alphas = np.zeros((chunk_size, n, r), dtype=FLOAT_DTYPE)
    for _ in range(n_chunks - 1):
        yield generate_random_alpha_matrices(chunk_size, n, r, alphas, make_epsilons)

    # Generate the last chunk
    alphas = np.zeros((last_chunk_size, n, r), dtype=FLOAT_DTYPE)
    yield generate_random_alpha_matrices(last_chunk_size, n, r, alphas, make_epsilons)


def generate_meshgrid_alpha_chunks(n_points: int, n: int, r: int, n_chunks: int = None):
    """
    Get all points in the n*r-dimensional space that are uniformly distributed
    and satisfy the constraint that coord_ij <= coord_i(j+1) for all i,j.

    Density to assure all possible chambers are found: 1 / (r! + 1)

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

    MAX_MEM_USAGE_MB = 5  # Maximum memory usage in MB per chunk
    A_nr = math.comb(n_points, r - 1) ** n  # Number of alpha matrices

    if n_chunks is None:
        # Chunk size required not to exceed MAX_MEM_USAGE_MB per chunk
        mem_usage_mb = A_nr * n * r * FLOAT_BYTES / 1000000
        required_chunks = math.ceil(mem_usage_mb / MAX_MEM_USAGE_MB)
        chunk_size = A_nr // required_chunks

    elif n_chunks > A_nr:
        raise Exception(
            f"Number of chunks: {n_chunks} is greater than the number of alpha matrices: {A_nr}."
        )
    else:
        chunk_size = A_nr // n_chunks
        required_chunks = n_chunks
        mem_usage_mb = chunk_size * n * r * FLOAT_BYTES / 1000000

        if mem_usage_mb > MAX_MEM_USAGE_MB:
            raise Exception(
                f"Memory usage for alpha matrices: {mem_usage_mb:.2f} MB is too high. Try a higher number of chunks."
            )

    # Ordered lists of size r-1 choosing from [1, npoints]
    combinations = itertools.combinations(range(1, n_points + 1), r - 1)

    # Variations with repetition
    alpha_indexes = itertools.product(combinations, repeat=n)

    # FILL UP N-1 CHUNKS
    alpha_chunk = np.zeros((chunk_size, n, r), dtype=FLOAT_DTYPE)
    alpha_count = 0
    for _ in range((required_chunks - 1) * chunk_size):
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
            # Fill with zeros to avoid memory leaks
            # alpha_chunk = np.zeros((chunk_size, n, r), dtype=FLOAT_DTYPE)
            alpha_chunk.fill(0)

    # FILL UP THE LAST CHUNK
    alpha_chunk = np.zeros((A_nr - (required_chunks - 1) * chunk_size, n, r))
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
    n: int, r: int, r_prime: int, n_chunks: int = None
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
    chunk_size = S_rp // n_chunks
    last_chunk_size = S_rp - (n_chunks - 1) * chunk_size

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
            # Fill with zeros to avoid memory leaks
            # N_chunk = np.zeros((chunk_size, n, r), dtype=INT_DTYPE)
            N_chunk.fill(0)

    # FILL UP THE LAST CHUNK
    N_chunk = np.zeros((last_chunk_size, n, r), dtype=INT_DTYPE)
    n_count = 0
    for variation in variations:
        # Generate the admissible matrix from the variation
        for i in range(n):
            for j in variation[i]:
                N_chunk[n_count, i, j] = 1

        n_count += 1

    yield N_chunk


# def generate_admissible_matrices_chunks(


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

    Exceptions
    ----------
        May raise an exception if the parameters are not of the correct shape.
    """
    alpha_sum = np.sum(alphas, axis=(1, 2)).reshape((alphas.shape[0], 1))
    alpha_tdot_N = np.tensordot(alphas, N_chunk, axes=([1, 2], [1, 2]))

    return (r_prime * d + r_prime * alpha_sum - r * alpha_tdot_N) / r


def calculate_M_fast_tensorized_decimal_memeff(
    r: int,
    alphas: np.ndarray,
    d: int,
    N_chunk: np.ndarray,
    r_prime: int,
    alpha_sum: np.ndarray,
    M_chunk_out: np.ndarray,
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
    alpha_sum : np.ndarray
        Sum of each alpha matrix  of shape (n_alphas, 1)
    M_chunk_out : np.ndarray
        Array of shape (n_alphas, S_rp_chunk) containing the M values for each
        alpha matrix and admissible matrix.

    Returns
    -------
    None

    Exceptions
    ----------
        May raise an exception if the parameters are not of the correct shape.
    """
    # Use einsum to avoid creating a large intermediate tensor
    print("alphas", alphas.shape)
    print("N_chunk", N_chunk.shape)
    print(M_chunk_out.shape)
    np.einsum(
        "ajk,bjk->ab",
        alphas,
        N_chunk,
        out=M_chunk_out,
    )

    # Multiply by r_prime * d + r_prime * alpha_sum - r * M_chunk_out
    M_chunk_out *= -r
    M_chunk_out += r_prime * d + r_prime * alpha_sum
    M_chunk_out /= r


def hash_M(M: np.ndarray):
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

    return M.tobytes()


def unhash_M(M_hash: bytes):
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
    S = len(M_hash) // INT_BYTES

    return np.frombuffer(M_hash, dtype=INT_DTYPE).reshape((S,))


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


# @memory_profiler.profile
def min_bound_chambers_chunks_N_alphas(
    n: int,
    r: int,
    d: int,
    n_alphas: int = 1000,
    alpha_chunks: int = 1,
    max_N_chunk_size: int = 1000,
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

    if n <= 1 and r <= 1:
        return 0, {}

    # Calculate the size of the M vectors
    S = calculate_S(n, r)
    print(f"S: {S}")

    # Parameters check
    assert n_alphas is not None
    assert alpha_chunks is not None and 0 < alpha_chunks
    assert max_N_chunk_size is not None and 0 < max_N_chunk_size

    alpha_chunks = min(alpha_chunks, n_alphas)
    N_chunks = math.ceil(S / max_N_chunk_size)
    print(f"alpha_chunks: {alpha_chunks}, N_chunks: {N_chunks}")

    # Initialize the dictionary of chambers
    chambers = {}

    # Calculate possible chunk sizes
    alpha_chunk_size = n_alphas // alpha_chunks
    N_chunk_size = S // N_chunks
    last_N_chunk_size = S - (N_chunks - 1) * N_chunk_size
    last_alpha_chunk_size = n_alphas - (alpha_chunks - 1) * alpha_chunk_size
    print(
        f"alpha_chunk_size: {alpha_chunk_size}, last_alpha_chunk_size: {last_alpha_chunk_size}, N_chunk_size: {N_chunk_size}, last_N_chunk_size: {last_N_chunk_size}"
    )

    # Initialize all chunk variables
    M_chunk_pointer = None
    M_chunk = np.zeros((alpha_chunk_size, S), dtype=FLOAT_DTYPE)
    M_last_chunk = np.zeros((last_alpha_chunk_size, S), dtype=FLOAT_DTYPE)

    M_chunk_chunk_pointer = None
    M_chunk_chunk = np.zeros((alpha_chunk_size, N_chunk_size), dtype=FLOAT_DTYPE)
    M_chunk_last_chunk = np.zeros(
        (alpha_chunk_size, last_N_chunk_size), dtype=FLOAT_DTYPE
    )
    M_last_chunk_chunk = np.zeros(
        (last_alpha_chunk_size, N_chunk_size), dtype=FLOAT_DTYPE
    )
    M_last_chunk_last_chunk = np.zeros(
        (last_alpha_chunk_size, last_N_chunk_size), dtype=FLOAT_DTYPE
    )

    # Generate all possible admissible matrices
    for alpha_chunk in generate_random_alpha_chunks(n_alphas, n, r, alpha_chunks):
        # Last chunk may have a different size
        if alpha_chunk.shape[0] == last_alpha_chunk_size:
            M_chunk_pointer = M_last_chunk
        else:
            M_chunk_pointer = M_chunk

        # Sum the alphas to get the alpha sums
        alpha_sum = np.sum(alpha_chunk, axis=(1, 2)).reshape((alpha_chunk.shape[0], 1))

        # Initialize M chunk of alphas
        cum_chunks_size = 0
        for r_prime in range(1, r):
            for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
                n, r, r_prime, N_chunks
            ):
                # Last chunk may have a different size
                if N_chunk.shape[0] == last_N_chunk_size:
                    if alpha_chunk.shape[0] == last_alpha_chunk_size:
                        M_chunk_chunk_pointer = M_last_chunk_last_chunk
                        print("last last")
                    else:
                        M_chunk_chunk_pointer = M_chunk_last_chunk
                        print("- last")
                else:
                    if alpha_chunk.shape[0] == last_alpha_chunk_size:
                        M_chunk_chunk_pointer = M_last_chunk_chunk
                        print("last -")
                    else:
                        M_chunk_chunk_pointer = M_chunk_chunk
                        print("- -")

                # Calculate the M chunk for the admissible matrices and the alpha matrices
                calculate_M_fast_tensorized_decimal_memeff(
                    r,
                    alpha_chunk,
                    d,
                    N_chunk,
                    r_prime,
                    alpha_sum,
                    M_chunk_chunk_pointer,
                )

                # Get the size of the chunk
                N_chunk_size = M_chunk_chunk.shape[1]

                # Add the M values to the M matrix
                M_chunk_pointer[
                    :, cum_chunks_size : cum_chunks_size + N_chunk_size
                ] = M_chunk_chunk

                # Add the size of the chunk to the cumulative size
                cum_chunks_size += N_chunk_size

                # gc.collect()

        # Add the unique non-degenerate M vectors hash to the chambers dictionary
        for i, m_dec in enumerate(M_chunk):
            if not is_degenerate(m_dec):
                m_vector = np.floor(m_dec).astype(INT_DTYPE)
                m_hash = hash_M(m_vector)
                chambers[m_hash] = alpha_chunk[i]

    return len(chambers), chambers


def count_chambers_by_chunks_N_alphas(n: int, r: int, d: int):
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

    Returns:
    --------
    n_chambers : int
        Number of chambers
    chambers : dict
        Dictionary containing the chambers. The keys are the M vectors hashes and the values
        are the alpha matrices belonging to each chamber.
    """

    # Initialize the M matrix
    n_alphas = math.comb(math.factorial(r), r - 1) ** n
    S = calculate_S(n, r, d)

    mem_usage_M_mb = n_alphas * S * INT_BYTES / 1000000

    # Too much memory usage
    if mem_usage_M_mb > 100:
        print(f"Memory usage for M: {mem_usage_M_mb:.2f} MB is too high.")
        return -1, {}

    M = np.zeros((n_alphas, S), dtype=INT_DTYPE)

    r_factorial = math.factorial(r)

    # Generate all possible admissible matrices
    cum_N_chunks_size = 0
    for r_prime in range(1, r):
        for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(n, r, r_prime):
            cum_alpha_chunks_size = 0
            for alpha_chunk in generate_meshgrid_alpha_chunks(n, r, r_factorial):
                # Calculate the M chunk for the admissible matrices and the alpha matrices
                M_chunk = calculate_M_fast_tensorized(
                    r, alpha_chunk, d, N_chunk, r_prime
                )

                # Get the size of the chunk
                alpha_chunk_size = alpha_chunk.shape[0]
                N_chunk_size = N_chunk.shape[0]

                # Add the M values to the M matrix
                M[
                    cum_alpha_chunks_size : cum_alpha_chunks_size + alpha_chunk_size,
                    cum_N_chunks_size : cum_N_chunks_size + N_chunk_size,
                ] = M_chunk

                # Add the size of the chunk to the cumulative size
                cum_alpha_chunks_size += alpha_chunk_size

            # Add the size of the chunk to the cumulative size
            cum_N_chunks_size += N_chunk_size

    # Calculate the hashes of the M vectors
    chambers = {}
    # Get the alpha representants indices
    for i, m in enumerate(M):
        m_hash = hash_M(m)
        chambers[m_hash] = i

    inverse_chambers = {v: k for k, v in chambers.items()}

    # Get the alpha representants
    alpha_index = 0
    for alpha_chunk in generate_meshgrid_alpha_chunks(n, r, r_factorial):
        for alpha in alpha_chunk:
            if alpha_index in inverse_chambers:
                chambers[inverse_chambers[alpha_index]] = alpha
            alpha_index += 1

    return len(chambers), chambers


def min_bound_chambers(
    max_n: int,
    max_r: int,
    n_alphas: int = None,
    alpha_chunks: int = None,
    N_chunks: int = None,
    out_file="min_chambers",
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

    # Check if data folder exists
    if not os.path.exists("data"):
        os.makedirs("data")

    out_path = "./data/" + out_file

    # Create the output file
    with open(out_path, "w") as f:
        f.write("n,r,d,n_chambers\n")

    times = []
    # For each n, r, d bomb chamber to find the minimum number of chambers
    with open(out_path, "a") as f:
        for n in range(1, max_n + 1):
            for r in range(1, max_r + 1):
                for d in range(r):
                    start = perf_counter()
                    n_chambers, _ = min_bound_chambers_chunks_N_alphas(
                        n, r, d, n_alphas, alpha_chunks, N_chunks
                    )
                    end = perf_counter()

                    # Write the results to the output file
                    f.write(f"{n},{r},{d},{n_chambers}\n")

                    print(f"n: {n}, r: {r}, d: {d}, n_chambers: {n_chambers}")

                    times.append(end - start)

    print(f"Total time: {sum(times):.2f} s")

    return times


def count_chambers(
    max_n: int,
    max_r: int,
    out_file="number_of_chambers.csv",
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
    out_file : str
        Output file name

    Returns
    -------
    None
    """

    # Check if data folder exists
    if not os.path.exists("data"):
        os.makedirs("data")

    out_path = "./data/" + out_file

    # Create the output file
    with open(out_path, "w") as f:
        f.write("n,r,d,n_chambers\n")

    times = []
    # For each n, r, d bomb chamber to find the minimum number of chambers
    with open(out_path, "a") as f:
        for n in range(1, max_n + 1):
            for r in range(1, max_r + 1):
                for d in range(r):
                    start = perf_counter()
                    n_chambers, _ = count_chambers_by_chunks_N_alphas_deterministic(
                        n, r, d
                    )
                    end = perf_counter()

                    # Write the results to the output file
                    f.write(f"{n},{r},{d},{n_chambers}\n")

                    print(f"n: {n}, r: {r}, d: {d}, n_chambers: {n_chambers}")

                    times.append(end - start)

    print(f"Total time: {sum(times):.2f} s")
    print(f"Average time: {sum(times)/len(times):.2f} s")

    return times


if __name__ == "__main__":
    max_n, max_r = 4, 4
    # count_chambers(max_n, max_r, f"number_of_chambers_max_n_{max_n}_max_r_{max_r}.csv")
    n_alphas, alpha_chunks, max_N_chunk_size = 2000, 2, 10000
    min_bound_chambers(
        max_n,
        max_r,
        n_alphas,
        alpha_chunks,
        max_N_chunk_size,
        f"min_chambers_max_n_{max_n}_max_r_{max_r}.csv",
    )
