import numpy as np
import itertools
from typing import Generator


def pullback(alpha: np.ndarray, d: int, sigma: list[int] | tuple[int]):
    """
    Parameters
    ----------
    alphas : np.ndarray
        Single alpha matrix of shape [n, r]
    d : int
        Degree of the bundle
    sigma : list
        List of length n with permutations of the alphas

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrix after applying the sigma operation
        int
            New degree of the bundle
    """

    return alpha[sigma, :], d


def hecke(alpha: np.ndarray, d: int, H: list[int] | tuple[int]):
    """
    Parameters
    ----------
    alpha : np.ndarray
        Single alpha matrix of shape [n, r]
    d : int
        Degree of the bundle
    H : list[int]
        Hecke operator. Vector of integers between 0 and r-1 of size n

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrix after applying the Hecke operator
        int
            New degree of the bundle
    """
    r: int = alpha.shape[1]
    for i, row in enumerate(alpha):
        alpha[i] -= row[H[i] % r]
        alpha[i] = np.roll(row, -H[i])
        alpha[i, -H[i] :] += 1
    return alpha, (d - sum(H)) % r


def dualization(alpha: np.ndarray, d: int):
    """
    Parameters
    ----------
    alpha : np.ndarray
        Single alpha matrix of shape [n, r]
    d : int
        Degree of the bundle

    Returns
    -------
    tuple:
        np.ndarray
            New alpha matrix after applying the dual operation
        int
            New degree of the bundle
    """
    return 1 - np.flip(alpha, axis=1), -d % alpha.shape[1]


def basic_transformation(
    alpha: np.ndarray,
    d: int,
    sigma: list[int] | tuple[int],
    s: int,
    H: list[int] | tuple[int],
):
    """
    Parameters
    ----------
    alpha : np.ndarray
        Single alpha matrix of shape [n, r]
    d : int
        Degree of the bundle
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
        int
            New degree of the bundle
    """
    alpha, d = pullback(alpha, d, sigma)
    alpha, d = hecke(alpha, d, H)
    alpha, d = dualization(alpha, d) if s == 1 else (alpha, d)
    return alpha, d


def generate_all_transformations(
    n: int, r: int
) -> Generator[tuple[int], int, tuple[int]]:
    """
    Generator that yields all possible basic transformations.
    A basic transformation is a tuple of the form (sigma, s, H) where:
    - sigma is a list of integers representing a permutation of the alphas
    - s is 1 if dualization is applied, -1 otherwise
    - H is a list of integers representing the Hecke operation for each alpha
    """

    for sigma in itertools.permutations(range(n)):
        for s in [-1, 1]:
            for H in itertools.product(range(r), repeat=n):
                yield sigma, s, H


if __name__ == "__main__":
    alpha = np.array([[0.1, 0.4, 0.7, 0.9], [0.2, 0.5, 0.6, 0.7]])
    d = 1

    sigma = [1, 0]
    print("Sigma operation")
    print(pullback(alpha, sigma, d))

    H = [1, 3]
    print("Hecke operation")
    print(hecke(alpha, H, d))

    print("Dual operation")
    print(dualization(alpha, d))

    print("All possible transformations")
    for t in generate_all_transformations(2, 4):
        print(t)
