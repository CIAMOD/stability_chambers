"""
Module: combinatorics.py

This module contains combinatorial utility functions for the alpha_chamber package.
These functions perform calculations such as:
    - S(n, r): a combinatorial sum that appears in the computation of the M vector.
    - get_r_prime: determines the r' value corresponding to a given index in the list of admissible matrices.

"""

import math
import numpy as np

def calculate_S(n: int, r: int, add_trivial_cases: bool = False) -> int:
    """
    Calculate S(n, r) = sum_{r'=1}^{r-1} (nchoosek(r, r'))^n.
    
    Parameters:
        n (int): Number of points.
        r (int): Rank.
        add_trivial_cases (bool, optional): Whether to add trivial cases.
    
    Returns:
        int: The computed S value.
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

def get_r_prime(n: int, r: int, k: int) -> int:
    """
    Get the r' value of the kth admissible matrix of shape (n, r).

    This function accumulates the combinatorial counts until the sum exceeds the
    provided index k, at which point it returns the corresponding r_prime.

    Parameters:
        n (int): Number of points.
        r (int): Rank of the matrix.
        k (int): The index (zero-based) of the admissible matrix.

    Returns:
        int: The corresponding r_prime for the kth matrix, or -1 if not found.
    """
    cumulative = 0
    r_choose_rp_pow_n = 1

    for r_prime in range(1, r):
        r_choose_rp_pow_n *= (r - r_prime + 1) ** n
        r_choose_rp_pow_n /= r_prime ** n
        cumulative += r_choose_rp_pow_n
        if cumulative > k:
            return r_prime

    return -1  # In case k is out of bounds.



if __name__ == "__main__":
    # Simple tests to verify functionality.
    n, r = 3, 5
    S_val = calculate_S(n, r)
    print(f"S({n}, {r}) =", S_val)
    
    # Test get_r_prime for a few indices.
    for k in range(10):
        rp = get_r_prime(n, r, k)
        print(f"For k = {k}, r_prime = {rp}")
