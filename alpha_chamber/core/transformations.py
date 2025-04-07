"""
Module: transformations.py

This module provides functions and a class to perform transformations on alpha matrices.
The available operations include:
  - pullback: Permute the rows of alpha matrices.
  - hecke: Apply a Hecke operator by shifting each row.
  - dualization: Reverse the order of columns and adjust values.
  - basic_transformation: A wrapper that applies pullback, then Hecke, and optionally dualization.
  - generate_all_transformations: Generator yielding all possible transformation tuples (sigma, s, H).
  - generate_d0_invariant_transformations: Generator yielding only those transformations for which the Hecke shift is degree‐invariant (i.e. sum(H) % r == 0).

Usage example:
    from alpha_chambers.core.transformations import Transformation

    # Example alpha matrix (shape: [batch, n, r])
    import numpy as np
    alpha = np.array([[0.1, 0.4, 0.7, 0.9],
                    [0.2, 0.5, 0.6, 0.7]])
    alpha = alpha[np.newaxis, :, :]
    d = 1

    # Apply a basic transformation:
    sigma = [1, 0]
    s = -1  # Use dualization
    H = [1, 3]
    new_alpha, new_d = Transformation.basic_transformation(alpha, d, sigma, s, H)
    print("Transformed alpha:", new_alpha)
    print("New degree:", new_d)
"""

import numpy as np
import itertools
import numba as nb
from typing import Generator, List, Tuple, Union

class Transformation:
    """
    Provides static methods to perform various transformations on alpha matrices.
    """

    @staticmethod
    def pullback(alphas: np.ndarray, sigma: Union[List[int], Tuple[int]]) -> np.ndarray:
        """
        Apply a pullback transformation by permuting the rows of the alpha matrices.
        
        Parameters:
            alphas (np.ndarray): Array of shape (batch, n, r).
            sigma (list or tuple): A permutation of indices of length n.
            
        Returns:
            np.ndarray: Alpha matrices with rows reordered.
        """
        return alphas[:, sigma, :]

    @staticmethod
    def hecke(alphas: np.ndarray, d: int, H: Union[List[int], Tuple[int]]) -> Tuple[np.ndarray, int]:
        """
        Apply the Hecke operator to alpha matrices.
        
        Parameters:
            alphas (np.ndarray): Array of shape (batch, n, r).
            d (int): Current degree.
            H (list or tuple): Hecke operator values for each row.
        
        Returns:
            tuple: (new_alphas, new_d) where new_alphas is the transformed matrix and new_d is the updated degree.
        """
        rows, col_idx = np.ogrid[:alphas.shape[1], :alphas.shape[2]]
        shifts = -np.array(H) % alphas.shape[2]
        col_idx = col_idx - shifts[:, np.newaxis]

        new_alphas = alphas[:, rows, col_idx]
        # Subtract the first element in each row from all elements.
        new_alphas = new_alphas - new_alphas[:, :, 0:1]
        # Ensure that negative values are wrapped back.
        new_alphas[new_alphas < 0] += 1
        new_d = (d - sum(H)) % alphas.shape[-1]
        return new_alphas, new_d

    @staticmethod
    def dualization(alphas: np.ndarray, d: int) -> Tuple[np.ndarray, int]:
        """
        Apply dualization by flipping the columns and adjusting the degree.
        
        Parameters:
            alphas (np.ndarray): Array of shape (batch, n, r).
            d (int): Current degree.
        
        Returns:
            tuple: (new_alphas, new_d) after dualization.
        """
        new_alphas = 1 - np.flip(alphas, axis=-1)
        new_d = (-d) % alphas.shape[-1]
        return new_alphas, new_d

    @staticmethod
    def basic_transformation(alphas: np.ndarray, d: int, sigma: Union[List[int], Tuple[int]], s: int, H: Union[List[int], Tuple[int]]) -> Tuple[np.ndarray, int]:
        """
        Perform a basic transformation by applying pullback, Hecke, and optionally dualization.
        
        Parameters:
            alphas (np.ndarray): Array of shape (batch, n, r).
            d (int): Current degree.
            sigma (list or tuple): Permutation for pullback.
            s (int): Sign indicator; if -1, dualization is applied after Hecke.
            H (list or tuple): Hecke operator values.
        
        Returns:
            tuple: (transformed alphas, new degree)
        """
        new_alphas = Transformation.pullback(alphas, sigma)
        new_alphas, new_d = Transformation.hecke(new_alphas, d, H)
        if s == -1:
            new_alphas, new_d = Transformation.dualization(new_alphas, new_d)
        return new_alphas, new_d

    @staticmethod
    def generate_all_transformations(n: int, r: int) -> Generator[Tuple[Tuple[int, ...], int, Tuple[int, ...]], None, None]:
        """
        Generate all possible basic transformations.
        
        Parameters:
            n (int): Number of points.
            r (int): Rank.
        
        Yields:
            tuple: (sigma, s, H) where sigma is a permutation of range(n),
                   s is either 1 or -1, and H is a tuple of length n with values in range(r).
        """
        for sigma in itertools.permutations(range(n)):
            for s in [1, -1]:
                for H in itertools.product(range(r), repeat=n):
                    yield sigma, s, H

    @staticmethod
    def generate_d0_invariant_transformations(n: int, r: int) -> Generator[Tuple[Tuple[int, ...], int, Tuple[int, ...]], None, None]:
        """
        Generate all transformations that leave the degree invariant (for d = 0).
        
        Parameters:
            n (int): Number of points.
            r (int): Rank.
        
        Yields:
            tuple: (sigma, s, H) such that sum(H) % r == 0.
        """
        for sigma in itertools.permutations(range(n)):
            for s in [1, -1]:
                for H in itertools.product(range(r), repeat=n):
                    if sum(H) % r != 0:
                        continue
                    yield sigma, s, H


@nb.njit
def shift_rows(alpha: np.ndarray, H: List[int]) -> np.ndarray:
    """
    Numba-accelerated function to shift each row of a single alpha matrix.
    
    Parameters:
        alpha (np.ndarray): 2D array of shape (n, r).
        H (list[int]): List of shift values for each row.
    
    Returns:
        np.ndarray: The shifted alpha matrix.
    """
    alpha = alpha.copy()
    for i, h in enumerate(H):
        alpha[i] = np.roll(alpha[i], -h)
    return alpha


if __name__ == "__main__":
    import numpy as np

    # Define a sample alpha matrix.
    alpha = np.array([
        [0.1, 0.4, 0.7, 0.9],
        [0.2, 0.5, 0.6, 0.7]
    ])
    alpha = alpha[np.newaxis, :, :]
    d = 1

    # Test pullback.
    sigma = [1, 0]
    pulled = Transformation.pullback(alpha, sigma)
    print("Pullback result:\n", pulled)

    # Test Hecke.
    H = [1, 3]
    hecke_result, new_d = Transformation.hecke(alpha, d, H)
    print("Hecke result:\n", hecke_result)
    print("New degree after Hecke:", new_d)

    # Test dualization.
    dualized, dual_d = Transformation.dualization(alpha, d)
    print("Dualization result:\n", dualized)
    print("New degree after dualization:", dual_d)

    # Test basic_transformation.
    s = -1  # Use dualization.
    basic_trans, basic_d = Transformation.basic_transformation(alpha, d, sigma, s, H)
    print("Basic transformation result:\n", basic_trans)
    print("New degree after basic transformation:", basic_d)

    # Test generators.
    print("First 5 all transformations for n=2, r=4:")
    for i, t in enumerate(Transformation.generate_all_transformations(2, 4)):
        if i < 5:
            print(t)
        else:
            break

    print("First 5 d0-invariant transformations for n=2, r=4:")
    for i, t in enumerate(Transformation.generate_d0_invariant_transformations(2, 4)):
        if i < 5:
            print(t)
        else:
            break
