import itertools
from typing import Generator

import numpy as np


def pullback(alphas: np.ndarray, d: np.array, sigma: list[int] | tuple[int]):
    """
    Parameters
    ----------
    alphas : np.ndarray
        System of weighrs with shape [BATCH, n, r]
    d : np.array
        Degree of the each bundle. Shape [D] same as alphas
    sigma : list
        List of length n with permutations of the alphas

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrices with shape [*, n, r]
        np.array
            New degree of each bundle
    """

    return alphas[:, sigma, :], d


def hecke(alphas: np.ndarray, d: np.array, H: list[int] | tuple[int]):
    """
    Parameters
    ----------
    alphas : np.ndarray
        Alpha matrices of shape [*, n, r]
    d : np.array
        Degree of the each bundle. Shape [*] same as alphas
    H : list[int]
        Hecke operator. Vector of integers between 0 and r-1 of size n

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrices with shape [*, n, r]
        np.array
            New degree of each bundle
    """
    rows, column_indices = np.ogrid[: alphas.shape[1], : alphas.shape[2]]
    shifts = -np.array(H) % alphas.shape[2]
    column_indices = column_indices - shifts[:, np.newaxis]

    # Roll each row independently
    new_alphas = alphas[:, rows, column_indices]
    # Substract first element of row to all elements
    new_alphas = new_alphas - new_alphas[:, :, 0:1]
    # Add 1 to negative values
    new_alphas[new_alphas < 0] += 1

    return new_alphas, (d - sum(H)) % alphas.shape[-1]


def dualization(alphas: np.ndarray, d: np.array):
    """
    Parameters
    ----------
    alphas : np.ndarray
        Alpha matrices of shape [*, n, r]
    d : np.array
        Degree of the each bundle. Shape [*] same as alphas

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrices with shape [*, n, r]
        np.array
            New degree of each bundle
    """
    return 1 - np.flip(alphas, axis=-1), -d % alphas.shape[-1]


def basic_transformation(
    alphas: np.ndarray,
    d: np.array,
    sigma: list[int] | tuple[int],
    s: int,
    H: list[int] | tuple[int],
) -> tuple[np.ndarray, np.array]:
    """
    Parameters
    ----------
    alphas : np.ndarray
        Alpha matrices of shape [*, n, r]
    d : np.array
        Degree of the each bundle. Shape [*] same as alphas
    sigma : list
        List of length n with permutations of the alphas
    s : int
        Sign of the dualization
    H : list[int]
        Hecke operator. Vector of integers between 0 and r-1 of size n

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrix after applying the basic transformation
        np.array
            New degree of each bundle
    """
    alphas, d = pullback(alphas, d, sigma)
    alphas, d = hecke(alphas, d, H)
    alphas, d = dualization(alphas, d) if s == -1 else (alphas, d)
    return alphas, d


def generate_all_transformations(
    n: int, r: int
) -> Generator[tuple[int], int, tuple[int]]:
    """
    Generator that yields all possible basic transformations.
    A basic transformation is a tuple of the form (sigma, s, H) where:
    - sigma is a list of integers representing a permutation of the alphas
    - s is -1 if dualization is applied, 1 otherwise
    - H is a list of integers representing the Hecke operation for each alpha
    """

    for sigma in itertools.permutations(range(n)):
        for s in [1, -1]:
            for H in itertools.product(range(r), repeat=n):
                yield sigma, s, H


def generate_d_invariant_transformations(
    n: int, r: int, d: int
) -> Generator[tuple[int], int, tuple[int]]:
    """
    Generator that yields all possible basic transformations that can lead to an automorphism.
    they must not change degree -> Hecke is restricted to sum(H) % r == 0

    A basic transformation is a tuple of the form (sigma, s, H) where:
    - sigma is a list of integers representing a permutation of the alphas
    - s is -1 if dualization is applied, 1 otherwise
    - H is a list of integers representing the Hecke operation for each alpha
    """
    for sigma in itertools.permutations(range(n)):
        for s in [1, -1] if -d % r == d else [1]:
            for H in itertools.product(range(r), repeat=n):
                if (d - sum(H)) % r != d:
                    continue
                yield sigma, s, H


def generate_d_invariant_transformations_no_pullback(
    n: int, r: int, d: int
) -> Generator[tuple[int], int, tuple[int]]:
    """
    Generator that yields all possible basic transformations that can lead to an automorphism.
    they must not change degree -> Hecke is restricted to sum(H) % r == 0

    A basic transformation is a tuple of the form (sigma, s, H) where:
    - sigma is a list of integers representing a permutation of the alphas
    - s is -1 if dualization is applied, 1 otherwise
    - H is a list of integers representing the Hecke operation for each alpha
    """
    for s in [1, -1] if -d % r == d else [1]:
        for H in itertools.product(range(r), repeat=n):
            if (d - sum(H)) % r != d:
                continue
            yield tuple(range(n)), s, H


def get_transformation_type_id(t: tuple) -> str:
    """
    Get the type of the transformation:
    - 0: Identity
    - 1: Pullback
    - 2: Hecke
    - 3: Pullback + Hecke
    - 4: Dualization
    - 5: Pullback + Dualization
    - 6: Hecke + Dualization
    - 7: Pullback + Hecke + Dualization
    """
    sigma, s, H = t

    pullback_ = 1 if any(h != i for i, h in enumerate(sigma)) else 0
    hecke_ = 2 if any(h != 0 for h in H) else 0
    dualization_ = 4 if s == -1 else 0

    return pullback_ + hecke_ + dualization_


if __name__ == "__main__":
    alpha = np.array(
        [
            [0.1, 0.4, 0.7, 0.9],
            [0.2, 0.5, 0.6, 0.7],
        ]
    )
    alpha = alpha[np.newaxis, :, :]
    d = 1

    sigma = [1, 0]
    print("Sigma operation")
    print(pullback(alpha, d, sigma))

    H = [1, 3]
    print("Hecke operation")
    print(hecke(alpha, d, H))

    print("Dual operation")
    print(dualization(alpha, d))

    print(
        type(generate_d_invariant_transformations),
        type(generate_d_invariant_transformations(2, 4, 1)),
    )
