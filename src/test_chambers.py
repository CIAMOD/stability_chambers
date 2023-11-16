import math
import numpy as np
from chambers import generate_random_alpha_chunks
from chambers import generate_meshgrid_alpha_chunks
from chambers import generate_admissible_matrices_fixed_r_prime_chunks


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
    n_chunks = 9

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

    # Check that the first column of each alpha matrix is 0
    for alpha_chunk in alpha_chunks:
        assert np.all(alpha_chunk[:, :, 0] == 0)

    # Check that the alpha matrices are sorted
    for alpha_chunk in alpha_chunks:
        assert np.all(np.diff(alpha_chunk, axis=2) >= 0)


def test_generate_admissible_matrices_fixed_r_prime_chunks():
    n = 3
    r = 2
    r_prime = 1
    n_chunks = 5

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
    S_rp = math.comb(n, r_prime) ** n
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
    assert len(admissible_matrices) == len(set(map(tuple, admissible_matrices)))


if __name__ == "__main__":
    # test_generate_random_alpha_chunks()
    # test_generate_meshgrid_alpha_chunks()
    test_generate_admissible_matrices_fixed_r_prime_chunks()
