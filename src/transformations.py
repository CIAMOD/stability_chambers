import numpy as np
import itertools
from typing import Generator
import numba as nb


def pullback(alphas: np.ndarray, d: np.array, sigma: list[int] | tuple[int]):
    """
    Parameters
    ----------
    alphas : np.ndarray
        Alpha matrices of shape [*, n, r]
    d : np.array
        Degree of the each bundle. Shape [*] same as alphas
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


def generate_all_d0_transformations(
    n: int, r: int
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
        for s in [1, -1]:
            for H in itertools.product(range(r), repeat=n):
                if sum(H) % r != 0:
                    continue
                yield sigma, s, H


@nb.njit
def shift_rows(alpha: np.ndarray, H: list[int]):
    """
    Eficient hecke with a single alpha matrix.
    """
    alpha = alpha.copy()
    for i, h in enumerate(H):
        alpha[i] = np.roll(alpha[i], -h)
    return alpha


def pullback2(alpha: np.ndarray, sigma: list[int] | tuple[int]):
    return alpha[sigma, :]


def hecke2(alpha: np.ndarray, H: list[int] | tuple[int]):
    alpha = shift_rows(alpha, H)
    alpha = alpha - alpha[:, 0:1]
    alpha[alpha < 0] += 1
    return alpha


def dualization2(alpha: np.ndarray):
    return 1 - np.flip(alpha, axis=0)


def basic_transformation2(
    alpha: np.ndarray,
    sigma: list[int] | tuple[int],
    s: int,
    H: list[int] | tuple[int],
) -> np.ndarray:
    alpha = pullback2(alpha, sigma)
    alpha = hecke2(alpha, H)
    alpha = dualization2(alpha) if s == -1 else alpha
    return alpha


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

    # print("All possible transformations")
    # for t in generate_all_transformations(2, 4):
    #     print(t)

    # import timeit

    # alpha = np.arange(16).reshape(4, 4)
    # H = [1, 3, 2, 0]
    # # alpha = alpha.copy()

    # # print(shift_rows2(alpha, H))
    # shift_rows2(alpha, H)
    # # assert np.allclose(shift_rows(alpha, H), shift_rows2(alpha, H))

    # t = timeit.timeit(lambda: shift_rows2(alpha, H), number=10000)
    # print(t)
