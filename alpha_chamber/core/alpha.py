"""
Module: alpha.py

This module defines the AlphaChamber class which encapsulates the operations on alpha matrices:
- Generating random alpha matrices.
- Computing the associated M vector for the matrices.
- Checking the validity of a given alpha matrix.

Usage Example:
    from alpha_chamber.core.alpha import AlphaChamber

    # Create an instance for n=3 points, rank r=4, and degree d=0.
    ac = AlphaChamber(n=3, r=4, d=0)
    
    # Generate 1000 random alpha matrices.
    alphas = ac.generate_random(n_alphas=1000, make_epsilons=True)
    
    # Compute the corresponding M vector.
    M = ac.compute_M_vector(max_chunk_size=1000)
    
    # Check if the first generated alpha matrix is valid.
    valid = ac.is_valid(alphas[0])
    print("Is first alpha valid?", valid)
"""

import numpy as np

# Import helper functions from your utils module.
from alpha_chamber.utils.general import (
    generate_random_alpha_matrices,
    calculate_M_vector,
    check_valid_alpha,
)


class AlphaChamber:
    """
    A class for generating and managing alpha matrices and their associated M vectors.
    
    Attributes:
        n (int): Number of points.
        r (int): Rank of the alpha matrices.
        d (int): Degree of the bundle (default is 0).
        alphas (np.ndarray): Array of generated alpha matrices.
        M (np.ndarray): Array of computed M vectors.
    """

    def __init__(self, n: int, r: int, d: int = 0):
        """
        Initialize an AlphaChamber instance.
        
        Args:
            n (int): Number of points.
            r (int): Rank of the matrix.
            d (int, optional): Degree of the bundle. Defaults to 0.
        """
        self.n = n
        self.r = r
        self.d = d
        self.alphas = None
        self.M = None

    def generate_random(self, n_alphas: int, make_epsilons: bool = True) -> np.ndarray:
        """
        Generate a set of random alpha matrices.
        
        Args:
            n_alphas (int): Number of alpha matrices to generate.
            make_epsilons (bool, optional): If True, sets the first column to zero.
                                             Defaults to True.
        
        Returns:
            np.ndarray: Array of shape (n_alphas, n, r) containing the generated matrices.
        """
        self.alphas = generate_random_alpha_matrices(n_alphas, self.n, self.r, make_epsilons)
        return self.alphas

    def compute_M_vector(self, max_chunk_size: int = 1000) -> np.ndarray:
        """
        Compute the M vector for the generated alpha matrices.
        
        Args:
            max_chunk_size (int, optional): Maximum chunk size for memory-efficient computation.
                                            Defaults to 1000.
        
        Returns:
            np.ndarray: M vector array of shape (n_alphas, S) where S is determined by n and r.
        """
        if self.alphas is None:
            raise ValueError("Alpha matrices not generated. Please call generate_random() first.")
        self.M = calculate_M_vector(self.alphas, self.d, max_chunk_size)
        return self.M

    def is_valid(self, alpha: np.ndarray) -> bool:
        """
        Check whether a given alpha matrix is valid.
        
        Args:
            alpha (np.ndarray): An alpha matrix of shape (n, r).
        
        Returns:
            bool: True if the matrix is valid, False otherwise.
        """
        return check_valid_alpha(alpha)


if __name__ == "__main__":
    # Example usage for testing the AlphaChamber class.
    print("Creating an AlphaChamber instance for n=3, r=4, d=0")
    ac = AlphaChamber(n=3, r=4, d=0)
    
    print("Generating 5 random alpha matrices...")
    alphas = ac.generate_random(n_alphas=5, make_epsilons=True)
    print("Alpha matrices:\n", alphas)
    
    print("Computing M vector with max_chunk_size=500...")
    M = ac.compute_M_vector(max_chunk_size=500)
    print("M vector:\n", M)
    
    print("Checking validity of the first alpha matrix...")
    valid = ac.is_valid(alphas[0])
    print("Is the first alpha matrix valid?", valid)
