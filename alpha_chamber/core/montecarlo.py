"""
Module: montecarlo.py

This module implements Monte Carlo methods to estimate the minimal number of chambers
by generating random alpha matrices and computing their associated M vectors.
It provides a class-based interface (MonteCarloEstimator) and includes a plotting
method to visualize the relative volumes of the chambers.

Usage example:
    from alpha_chamber.core.montecarlo import MonteCarloEstimator

    estimator = MonteCarloEstimator(n=6, r=2, d=0, n_alphas=1000000, verbose=True, show_plots=True)
    results = estimator.compute_min_bound_chambers()
    estimator.plot_relative_volumes(results[(6, 2, (0,))]["chamber_dicts"])
"""

import numpy as np
from time import perf_counter
import matplotlib.pyplot as plt

from alpha_chamber.utils import (
    calculate_S,
    generate_random_alpha_chunks,
    generate_admissible_matrices_fixed_r_prime_chunks,
    get_efficient_chunk_sizes,
    calculate_M_fast_tensorized_decimal
)


class MonteCarloEstimator:
    """
    A class to perform Monte Carlo estimation of the minimal number of chambers.

    Parameters:
        n (int): Number of points.
        r (int): Rank of the matrix.
        d (int or None): Degree. If None, estimation is performed for each d in range(r).
        n_alphas (int): Number of random alpha matrices to generate.
        show_plots (bool): Whether to display plots.
        verbose (bool): If True, print progress and diagnostic messages.
    """

    def __init__(self, n: int, r: int, d: int = None, n_alphas: int = 1000, show_plots: bool = False, verbose: bool = False):
        self.n = n
        self.r = r
        self.d = d
        self.n_alphas = n_alphas
        self.show_plots = show_plots
        self.verbose = verbose

    def _min_bound_chambers_chunks_N_alphas(self, d: int) -> tuple[int, dict]:
        """
        Compute the number of chambers for given n, r, and degree d
        using random alpha chunks and their computed M vectors.

        Returns:
            tuple: (n_chambers, chambers) where chambers is a dictionary mapping
                    an M vector hash (bytes) to a dict with a representative α-matrix and a count.
        """
        # Compute S(n, r) and ensure we have a valid size.
        S = calculate_S(self.n, self.r)
        if S == 0:
            return 1, {}

        # Determine optimal chunk sizes for α and admissible matrices.
        max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(self.n, self.r, self.n_alphas)

        chambers = {}
        cum_alpha_chunks_size = 0

        # Process random alpha matrices in chunks.
        for alpha_chunk in generate_random_alpha_chunks(self.n_alphas, self.n, self.r, max_alpha_chunk_size):
            alpha_chunk_size = alpha_chunk.shape[0]
            # Create an array to hold the M values for the current chunk.
            M_chunk = np.zeros((alpha_chunk_size, S), dtype=np.int16)
            cum_chunks_size = 0
            for r_prime in range(1, self.r):
                for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(self.n, self.r, r_prime, max_N_chunk_size):
                    N_chunk_size = N_chunk.shape[0]
                    M_values = calculate_M_fast_tensorized_decimal(self.r, alpha_chunk, d, N_chunk, r_prime)
                    # Ensure M_values has the proper shape before flooring.
                    M_chunk[:, cum_chunks_size:cum_chunks_size + N_chunk_size] = np.floor(M_values.squeeze())
                    cum_chunks_size += N_chunk_size

            # For each α-matrix in the chunk, generate a hash of its M vector.
            out = np.zeros((S,), dtype=np.int16)
            for i, m_dec in enumerate(M_chunk):
                np.floor(m_dec, out=out, casting="unsafe")
                m_hash = out.tobytes()
                if m_hash not in chambers:
                    chambers[m_hash] = {
                        "representative": alpha_chunk[i].tobytes(),
                        "count": 1
                    }
                else:
                    chambers[m_hash]["count"] += 1

            cum_alpha_chunks_size += alpha_chunk_size
            if self.verbose:
                progress = cum_alpha_chunks_size / self.n_alphas
                progress_bar = "[" + "".join("#" if progress >= i / 20 else " " for i in range(1, 21)) + f"] {progress*100:.3f}%"
                print(f"{progress_bar} | Found {len(chambers):,} chambers!", end="\r")

        if self.verbose:
            print(f"\nFinal: Found {len(chambers):,} chambers!")
        return len(chambers), chambers

    def compute_min_bound_chambers(self) -> dict:
        """
        Compute the minimal bound of chambers for the specified parameters.
        If d is None, the estimation is performed for each degree from 0 to r-1.

        Returns:
            dict: A dictionary with keys (n, r, d_tuple) mapping to a dict containing:
                  - 'chamber_counts': list of chamber counts for each degree,
                  - 'time': elapsed time,
                  - 'chamber_dicts': list of corresponding chambers dictionaries.
        """
        results = {}
        ns = [self.n] if isinstance(self.n, int) else list(self.n)
        rs = [self.r] if isinstance(self.r, int) else list(self.r)
        if self.d is None:
            ds = list(range(self.r))
        else:
            ds = [self.d]

        total_time = 0.0
        for n_val in ns:
            for r_val in rs:
                chamber_counts = []
                chamber_dicts = []
                start = perf_counter()
                for d_val in ds:
                    if self.verbose:
                        print(f"Processing n={n_val}, r={r_val}, d={d_val}...")
                    n_chambers, chambers = self._min_bound_chambers_chunks_N_alphas(d_val)
                    chamber_counts.append(n_chambers)
                    chamber_dicts.append(chambers)
                elapsed = perf_counter() - start
                total_time += elapsed
                results[(n_val, r_val, tuple(ds))] = {
                    "chamber_counts": chamber_counts,
                    "time": elapsed,
                    "chamber_dicts": chamber_dicts
                }
                if self.verbose:
                    print(f"n: {n_val}, r: {r_val}, chamber counts: {chamber_counts}, time: {elapsed:.2f} s")
        if self.verbose:
            print(f"Total time: {total_time:.2f} s")
        return results
    
    def get_chamber_dicts_montecarlo(self) -> tuple[dict, dict]:
        """Compute and return the chamber dictionary mappings using Monte Carlo sampling.
        
        Returns:
            tuple: A tuple (alpha_to_M, M_to_alpha) where:
                - alpha_to_M maps (alpha_hash, d) to the corresponding M vector hash,
                - M_to_alpha maps (M_hash, d) to a representative alpha_hash.
        """
        
        max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(self.n, self.r, self.n_alphas)

        alpha_to_M: dict[tuple[bytes, int], bytes] = {}
        M_to_alpha: dict[tuple[bytes, int], bytes] = {}

        for d in range(self.r):
            _, chambers = self._min_bound_chambers_chunks_N_alphas(d)

            for m_hash in chambers:
                alpha_hash = chambers[m_hash]["representative"]
                alpha_to_M[(alpha_hash, d)] = m_hash
                M_to_alpha[(m_hash, d)] = alpha_hash

        return alpha_to_M, M_to_alpha


    def plot_relative_volumes(self, chamber_dicts: list) -> plt.Figure:
        """
        Plot the relative volumes of chambers to help visually identify clusters.

        Parameters:
            chamber_dicts (list): A list of chambers dictionaries for each degree.

        Returns:
            matplotlib.figure.Figure: The generated figure.
        """
        fig = plt.figure()
        # Collect counts from all provided chamber dictionaries.
        counts = []
        for chambers in chamber_dicts:
            counts.extend([chambers[m_hash]["count"] for m_hash in chambers])
        if not counts:
            return fig
        max_vol = max(counts)
        rel_vols = [count / max_vol for count in counts]
        y_vals = [0.5 + (2 * np.random.rand() - 1) / 4 for _ in rel_vols]
        plt.plot(rel_vols, y_vals, "o", markersize=5, label=f"n_chambers: {len(chamber_dicts[0])}")
        plt.title(f"n: {self.n}, r: {self.r}")
        plt.xlabel("Relative Volume")
        plt.ylabel("Chambers")
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.legend(loc="upper left")
        if self.show_plots:
            plt.show()
        return fig


# For testing and command-line usage.
if __name__ == "__main__":
    # Example usage: estimate chambers for n=6, r=2, d=0 using 1,000,000 alpha matrices.
    n, r, d = 6, 2, 0
    n_alphas = 1000000
    estimator = MonteCarloEstimator(n=n, r=r, d=d, n_alphas=n_alphas, verbose=True, show_plots=True)
    results = estimator.compute_min_bound_chambers()
    # If a single degree is used, plot relative volumes for that degree.
    if d is not None:
        key = (n, r, (d,))
        estimator.plot_relative_volumes(results[key]["chamber_dicts"])
    else:
        key = (n, r, tuple(range(r)))
        estimator.plot_relative_volumes(results[key]["chamber_dicts"])
