"""
Module: general.py

This module provides general utility functions for the alpha_chamber package.
It includes functions for generating random alpha matrices and their chunks,
creating admissible matrices (and chunks thereof), computing the M vector,
and converting hashed representations back to arrays. It also provides helper
functions to compute bounds for hyperplane intersections with the simplex and to
generate the list of possible planes.
"""

import math
import itertools
import numpy as np
from time import perf_counter
from alpha_chamber.utils.combinatorics import *
from alpha_chamber.utils.config import *

def check_valid_alpha(alpha: np.ndarray):
    """
    Check if the alpha matrix is valid.
    """
    if len(alpha.shape) != 2:
        return False

    # All alphas must be sorted
    if not np.all(np.diff(alpha, axis=1) > 0):
        return False

    # All alphas must be contained in [a, a+1)
    if not np.all(np.diff(alpha, axis=1) < 1):
        return False

    return True

def generate_random_alpha_matrices(n_alphas: int, n: int, r: int, make_epsilons: bool = True) -> np.ndarray:
    """
    Generate n_alphas random alpha matrices.
    
    Parameters:
        n_alphas (int): Number of alpha matrices to generate.
        n (int): Number of points.
        r (int): Rank of the matrix.
        make_epsilons (bool, optional): If True, set the first column to zero.
    
    Returns:
        np.ndarray: Array of shape (n_alphas, n, r) containing the random alpha matrices.
    """

    # Random numbers between [0, 1)
    alphas = np.random.uniform(size=(n_alphas, n, r))
    if make_epsilons:
        alphas[:, :, 0] = 0

    # sort the alpha matrices
    alphas = np.sort(alphas, axis=2)

    return alphas


def generate_random_alpha_chunks(n_alphas: int, n: int, r: int, chunk_size: int, make_epsilons: bool = True):
    """
    Generate n_alphas random alpha matrices in chunks to avoid memory overflow.
    
    Parameters:
        n_alphas (int): Total number of alpha matrices to generate.
        n (int): Number of points.
        r (int): Rank of the matrix.
        chunk_size (int): Size of each chunk.
        make_epsilons (bool, optional): If True, set the first column to zero.
    
    Yields:
        np.ndarray: A chunk of alpha matrices of shape (chunk_size, n, r).
    """

    assert 0 < n_alphas
    assert 0 < n and 1 < r
    assert 0 < chunk_size <= n_alphas

    n_chunks = math.ceil(n_alphas / chunk_size)

    # Generate N-1 chunks
    for _ in range(n_chunks - 1):
        yield generate_random_alpha_matrices(chunk_size, n, r, make_epsilons)

    # Last chunk
    yield generate_random_alpha_matrices(
        n_alphas - (n_chunks - 1) * chunk_size, n, r, make_epsilons
    )


def generate_admissible_matrices_fixed_r_prime(n: int, r: int, r_prime: int, remove_even_symetry: bool = False):
    """
    Generate all possible admissible matrices of shape (n, r) with a fixed sum (r_prime) of the first row.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank of the matrix.
        r_prime (int): Sum of the first row of the admissible matrix.
        remove_even_symetry (bool, optional): If True, remove even symmetry cases.
    
    Yields:
        np.ndarray: An admissible matrix of shape (n, r).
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


def generate_admissible_matrices_fixed_r_prime_chunks(n: int, r: int, r_prime: int, chunk_size: int):
    """
    Generate chunks of admissible matrices with a fixed r_prime.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank of the matrix.
        r_prime (int): Fixed sum for the first row.
        chunk_size (int): Maximum number of matrices per chunk.
    
    Yields:
        np.ndarray: A chunk of admissible matrices of shape (chunk_size, n, r).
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


def get_efficient_chunk_sizes(n: int, r: int, n_alphas: int) -> tuple[int, int]:
    """
    Determine optimal chunk sizes for processing alpha matrices and admissible matrices,
    based on a maximum allowed memory usage.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank.
        n_alphas (int): Number of alpha matrices.
    
    Returns:
        tuple: (alpha_chunk_size, N_chunk_size)
    """

     # Maximum memory usage of a M_chunk (M vectors for a given chunk of alpha matrices)
    max_mem_usage_total_bytes = CONFIG.get("memory", {}).get("max_usage_bytes", 500000000)

    S = calculate_S(n, r)

    if S == 0:
        return 1, 1

    # Check if single M vector exceeds the memory capacity
    assert (
        S * FLOAT_BYTES <= max_mem_usage_total_bytes
    ), f"A single M vector exceeds the memory capacity: {(S * FLOAT_BYTES) // 1000000} > {max_mem_usage_total_bytes//1000000} MB"

    max_mem_usage_per_chunk_bytes = CONFIG.get("memory", {}).get("max_usage_per_chunk_bytes", 100000000)

    # Fill a chunk with 100Mb resembling a square matrix as much as possible.
    x = math.floor(math.sqrt(max_mem_usage_per_chunk_bytes / FLOAT_BYTES))
    if x > min(n_alphas, S):
        x = min(n_alphas, S)

        mem_usage_square_bytes = x**2 * FLOAT_BYTES
        free_mem_usage_bytes = max_mem_usage_per_chunk_bytes - mem_usage_square_bytes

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


def get_efficient_N_chunk_size(n: int, r: int, n_alphas: int) -> int:
    """
    Determine an efficient chunk size for computing the M vector.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank.
        n_alphas (int): Number of alpha matrices.
    
    Returns:
        int: The optimal N chunk size.
    """
    max_mem_usage_total_bytes = CONFIG.get("memory", {}).get("max_usage_bytes", 500000000)

    S = calculate_S(n, r)
    
    mem_usage = n_alphas * S * FLOAT_BYTES
    
    if mem_usage <= max_mem_usage_total_bytes:
        return S
    else:
        return math.floor(max_mem_usage_total_bytes / (n_alphas * FLOAT_BYTES))


def calculate_M_fast_tensorized_decimal(r: int, alphas: np.ndarray, d: int, N_chunk: np.ndarray, r_prime: int):
    """
    Calculate M values using tensorized operations for a given chunk of admissible matrices.
    
    Parameters:
        r (int): Rank of the matrix.
        alphas (np.ndarray): Array of alpha matrices with shape (n_alphas, n, r).
        d (int): Degree.
        N_chunk (np.ndarray): Chunk of admissible matrices with shape (chunk_size, n, r).
        r_prime (int): Fixed value of r_prime for this chunk.
    
    Returns:
        np.ndarray: Array of M values with shape (n_alphas, chunk_size).
    """
    alpha_sum = np.sum(alphas, axis=(1, 2)).reshape((alphas.shape[0], 1))
    alpha_tdot_N = np.tensordot(alphas, N_chunk, axes=([1, 2], [1, 2]))
    return (r_prime * (d + alpha_sum) - r * alpha_tdot_N) / r


def calculate_M_vector(alphas: np.ndarray, d: int, max_N_chunk_size: int = 1000) -> np.ndarray:
    """
    Calculate the M vector for each alpha matrix.
    
    Parameters:
        alphas (np.ndarray): Array of alpha matrices (shape: [n_alphas, n, r]).
        d (int): Degree.
        max_N_chunk_size (int, optional): Maximum chunk size for admissible matrices. Defaults to 1000.
    
    Returns:
        np.ndarray: M vector array of shape (n_alphas, S), where S is computed by calculate_S.
    """
    # Add batch dimension to alpha
    if len(alphas.shape) == 2:
        alphas = np.expand_dims(alphas, axis=0)

    n_alphas, n, r = alphas.shape
    
    # Create empty M vector
    S = calculate_S(n, r)
    M = np.zeros((n_alphas, S), dtype=INT_DTYPE)

    index = 0
    for r_prime in range(1, r):
        for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(n, r, r_prime, max_N_chunk_size):
            N_chunk_size = N_chunk.shape[0]
            M[:, index:index + N_chunk_size] = np.floor(
                calculate_M_fast_tensorized_decimal(r, alphas, d, N_chunk, r_prime).squeeze()
            )
            index += N_chunk_size
    return M


def unhash_M_vector(M_hash: bytes) -> np.ndarray:
    """
    Convert an M vector hash back to a numpy array.
    
    Parameters:
        M_hash (bytes): Hash of the M vector.
    
    Returns:
        np.ndarray: M vector as a 1D numpy array.
    """
    return np.frombuffer(M_hash, dtype=INT_DTYPE).reshape(-1)


def unhash_alpha_matrix(alpha_hash: bytes, n: int, r: int) -> np.ndarray:
    """
    Convert an alpha matrix hash back to a numpy array.
    
    Parameters:
        alpha_hash (bytes): Hash of the alpha matrix.
        n (int): Number of points.
        r (int): Rank.
    
    Returns:
        np.ndarray: Alpha matrix of shape (n, r).
    """
    return np.frombuffer(alpha_hash, dtype=FLOAT_DTYPE).reshape((n, r))


def get_plane_intercept_bounds(v: np.ndarray) -> tuple[float, float]:
    """
    Compute the lower and upper intercept bounds for a given vector v
    when intersecting with the simplex.

    0<e_1<e_2<...<e_r<1

    the plane coefficients are either r' (positive) or r' - r (negative)

    thus, the minimum value they will reach will happen when negative coefficients are at the end.
    There can be a few positive if there are more negatives after that. Thats why we do a cum sum from the end,
    and then we get the minimum value. Same for the maximum value. We add a column of zeros since the minimum value
    can be 0 and tha maximum is also 0 at least.

    This gets the tightest bounds for one row. Then we add all the rows up to get the bounds for the whole plane.
    
    Parameters:
        v (np.ndarray): A vector (typically derived from an admissible matrix).
    
    Returns:
        tuple: (lower_bound, upper_bound)
    """
    # Reverse v in dim 1
    v_reversed = v[:, ::-1]

    # Cumsum along dim 1
    cumsums = np.cumsum(v_reversed, axis=1)
    
    # Add column of zeros
    cumsums = np.hstack((np.zeros_like(cumsums[:, :1]), cumsums))
    
    # Get the lower and upper bounds
    lower_bound = cumsums.min(axis=1).sum()
    upper_bound = cumsums.max(axis=1).sum()
    return lower_bound + 1, upper_bound - 1


def get_planes(n: int, r: int, d: int, use_epsilons: bool = False):
    """
    Generate all planes that intersect with the simplex.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank.
        d (int): Degree.
        use_epsilons (bool, optional): If True, adjust the admissible matrix by removing the first column.
    
    Returns:
        list: A list of tuples (v, ks), where v is the normal vector and ks is a list of intercepts.
    """# print(f"n={n}, r={r}, d={d}")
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
                kp for kp in range(lower2, upper2 + 1) if (kp + r_prime * d) % r == 0
            ]
            if len(ks2) > 0:
                new_planes.append((v, ks2))
        planes += new_planes
    return planes


if __name__ == "__main__":
    # Simple test for get_planes
    n, r, d = 2, 2, 0
    planes = get_planes(n, r, d, use_epsilons=True)
    print(f"Number of planes: {len(planes)}")
    for plane in planes:
        print(plane)
