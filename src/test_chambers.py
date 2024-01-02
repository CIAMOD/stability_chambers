import math
import numpy as np
from chambers import generate_random_alpha_chunks
from chambers import generate_meshgrid_alpha_chunks
from chambers import generate_admissible_matrices_fixed_r_prime_chunks
from chambers import get_efficient_chunk_sizes
from number_of_admissible_n_analisys import calculate_S

INT_DTYPE = np.int32
FLOAT_DTYPE = np.float64


def test_generate_random_alpha_chunks():
    n_alphas = 11
    n = 3
    r = 2
    n_chunks = 5

    alpha_chunks = list(generate_random_alpha_chunks(n_alphas, n, r, n_chunks=n_chunks))

    for alpha_chunk in alpha_chunks:
        print("Chunk:")
        print(alpha_chunk)

    print("Number of alphas:", sum(len(alpha_chunk) for alpha_chunk in alpha_chunks))
    print("Number of chunks:", len(alpha_chunks))

    # Check that the number of chunks is correct
    assert len(alpha_chunks) == n_chunks

    # Check that the total number of alphas is correct
    assert sum(len(alpha_chunk) for alpha_chunk in alpha_chunks) == n_alphas

    # Check that all alpha matrices are between 0 and 1
    for alpha_chunk in alpha_chunks:
        assert np.all(alpha_chunk >= 0) and np.all(alpha_chunk < 1)

    # Check that the first column of each alpha matrix is 0
    for alpha_chunk in alpha_chunks:
        assert np.all(alpha_chunk[:, :, 0] == 0)

    # Check that the alpha matrices are sorted
    for alpha_chunk in alpha_chunks:
        assert np.all(np.diff(alpha_chunk, axis=2) >= 0)


def test_generate_meshgrid_alpha_chunks():
    n_points = 3
    n = 3
    r = 2
    n_chunks = 8

    alpha_chunks = list(
        generate_meshgrid_alpha_chunks(n_points, n, r, n_chunks=n_chunks)
    )

    for alpha_chunk in alpha_chunks:
        print("Chunk:")
        print(alpha_chunk)

    print("Number of alphas:", sum(len(alpha_chunk) for alpha_chunk in alpha_chunks))
    print("Number of chunks:", len(alpha_chunks))

    # Check that the number of chunks is correct
    assert len(alpha_chunks) == n_chunks

    # Check that the total number of alphas is correct
    n_alphas = math.comb(n_points, r - 1) ** n
    assert sum(len(alpha_chunk) for alpha_chunk in alpha_chunks) == n_alphas

    # Check that all alpha matrices are between 0 and 1
    for alpha_chunk in alpha_chunks:
        assert np.all(alpha_chunk >= 0) and np.all(alpha_chunk < 1)

    # Check that the alpha matrices are sorted
    for alpha_chunk in alpha_chunks:
        assert np.all(np.diff(alpha_chunk, axis=2) >= 0)


def test_generate_admissible_matrices_fixed_r_prime_chunks():
    n = 3
    r = 3
    r_prime = 1
    n_chunks = 9

    admissible_matrices_chunks = list(
        generate_admissible_matrices_fixed_r_prime_chunks(
            n, r, r_prime, n_chunks=n_chunks
        )
    )

    for admissible_matrices_chunk in admissible_matrices_chunks:
        print("Chunk:")
        print(admissible_matrices_chunk)

    print(
        "Number of admissible matrices:",
        sum(
            len(admissible_matrices_chunk)
            for admissible_matrices_chunk in admissible_matrices_chunks
        ),
    )
    print("Number of chunks:", len(admissible_matrices_chunks))

    # Check that the number of chunks is correct
    assert len(admissible_matrices_chunks) == n_chunks

    # Check that the total number of admissible matrices is correct
    S_rp = math.comb(r, r_prime) ** n
    print("S_rp:", S_rp)
    assert (
        sum(
            len(admissible_matrices_chunk)
            for admissible_matrices_chunk in admissible_matrices_chunks
        )
        == S_rp
    )

    # Check that all admissible matrices have the correct shape
    for admissible_matrices_chunk in admissible_matrices_chunks:
        assert admissible_matrices_chunk.shape == (len(admissible_matrices_chunk), n, r)

    # Check that all admissible matrices are unique
    admissible_matrices = np.concatenate(admissible_matrices_chunks, axis=0)
    admissible_matrices = admissible_matrices.reshape(-1, n * r)
    assert len(set(map(bytes, admissible_matrices))) == len(admissible_matrices)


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


if __name__ == "__main__":
    # test_generate_random_alpha_chunks()
    # test_generate_meshgrid_alpha_chunks()
    # test_generate_admissible_matrices_fixed_r_prime_chunks()

    n_points = 3
    n, r, d, r_prime = 2, 2, 1, 1
    alpha_chunk = next(generate_meshgrid_alpha_chunks(n_points, n, r))
    N_chunk = next(
        generate_admissible_matrices_fixed_r_prime_chunks(n, r, r_prime, chunk_size=1)
    )

    print("alpha_chunk:")
    print(alpha_chunk)
    # print("N_chunk:")
    # print(N_chunk)

    # M = calculate_M_fast_tensorized_decimal(r, alpha_chunk, d, N_chunk, r_prime)
    # print("M:")
    # print(M)
    # print(np.floor(M).astype(INT_DTYPE))

    # print("S:", calculate_S(4, 5))
    # print(get_efficient_chunk_sizes(4, 5, 10000))
