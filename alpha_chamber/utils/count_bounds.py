"""
Module: plot_computations.py

This module provides several utility functions for counting planes and bounds,
which are useful for analyzing the intersection of hyperplanes with the simplex.
It uses helper functions from the combinatorics and general modules.
"""

import math
import pandas as pd
import os
from time import perf_counter

from alpha_chamber.utils.combinatorics import calculate_S
from alpha_chamber.utils.general import (
    generate_admissible_matrices_fixed_r_prime,
    get_plane_intercept_bounds,
)


def count_planes(n: int, r: int, verbose: bool = False) -> int:
    """Count all planes that intersect with the simplex.

    This function iterates over admissible matrices (with even symmetry removed)
    for each r_prime from 1 to r//2 (to remove odd symmetry) and computes the intercept
    bounds. It then calculates the number of valid intercepts (planes) by dividing the
    interval length by r.

    Args:
        n (int): Number of points (rows) in the alpha matrix.
        r (int): Rank (number of columns) of the alpha matrix.
        verbose (bool, optional): If True, prints progress and diagnostic information.

    Returns:
        int: The total number of planes (intercepts) that intersect with the simplex.
    """
    if verbose:
        print(f"Counting planes for n={n}, r={r}")

    start = perf_counter()
    U_k, L_k = [0] * r, [0] * r
    n_planes = 0

    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, True):
            # Remove the first column, as these values are used for epsilons.
            n_ = n_[:, 1:]
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            first_k = r * int(lower / r) if lower <= 0 else r * (lower // r + 1)
            n_planes += 0 if first_k > upper else (upper - first_k) // r + 1
            L_k[lower % r] += 1
            U_k[upper % r] += 1

    if verbose:
        elapsed = perf_counter() - start
        print(f"Found {n_planes} planes in {elapsed:.2f} seconds")
        print(f"L_k: {L_k} (Sum: {sum(L_k)})")
        print(f"U_k: {U_k} (Sum: {sum(U_k)})")
        print(f"Total number of admissible matrices (S): {calculate_S(n, r)}")

    return n_planes


def check_shifted_list(list1, list2) -> int:
    """Determine the number of shifts needed to align two lists.

    This function rotates the second list until it matches the first list.
    If the two lists cannot be aligned after len(list1) shifts, it returns -1.

    Args:
        list1 (list): The reference list.
        list2 (list): The list to be shifted.

    Returns:
        int: The number of shifts required to align list2 with list1, or -1 if not possible.
    """
    if len(list1) != len(list2):
        return -1
    for i in range(len(list1)):
        if list1 == list2:
            return i
        list2 = list2[1:] + [list2[0]]
    return -1


def count_bounds_mod_r_n1(max_r: int, verbose: bool = False) -> None:
    """Count bounds for n=1 and write the results to a CSV file.

    For each rank r from the last computed value up to max_r, the function:
      - Iterates over r_prime from 1 to r-1,
      - Computes the lower and upper intercept bounds for each admissible matrix,
      - Aggregates the counts modulo r for both lower and upper bounds,
      - Writes the results to 'data/bounds_mod_r_n1.csv'.

    Args:
        max_r (int): The maximum rank to compute bounds for.
        verbose (bool, optional): If True, prints progress and diagnostic information.
    """
    n = 1
    last_r = 1

    if "bounds_mod_r_n1.csv" in os.listdir("data"):
        data = pd.read_csv("data/bounds_mod_r_n1.csv", quotechar='"', skipinitialspace=True)
        if data["r"].max() >= max_r:
            print("Data already computed!")
            return
        else:
            last_r = data["r"].max()
    else:
        with open("data/bounds_mod_r_n1.csv", "w") as file:
            file.write("r, L_k, U_k, S/r, S\n")

    for r in range(last_r + 1, max_r + 1):
        if verbose:
            print(f"Counting bounds for n={n}, r={r}")

        U_k, L_k = [0] * r, [0] * r
        for r_prime in range(1, r):
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                L_k[lower % r] += 1
                U_k[upper % r] += 1

        S = calculate_S(n, r)
        with open("data/bounds_mod_r_n1.csv", "a") as file:
            file.write(f'{r}, "{L_k}", "{U_k}", {S // r}, {S}\n')

        if verbose:
            print(f"L_k: {L_k}")
            print(f"U_k: {U_k}")
            print(f"S/r: {S // r}")
            print(f"S: {S}")


def count_bounds_mod_r_n1_rp(max_r: int, verbose: bool = False) -> None:
    """Count detailed bounds per r_prime for n=1 and write results to a text file.

    For each rank r from the last computed value up to max_r, the function:
      - Iterates over r_prime from 1 to r-1,
      - Computes the lower and upper intercept bounds (with open interval adjustment)
        for each admissible matrix,
      - Aggregates the counts modulo r for both lower and upper bounds,
      - Validates the calculations with assertions,
      - Appends the results (including computed shifts) to 'data/bounds_mod_r_n1_rp.txt'.

    Args:
        max_r (int): The maximum rank for which to compute the detailed bounds.
        verbose (bool, optional): If True, prints detailed progress information.
    """
    n = 1
    last_r = 1
    if "bounds_mod_r_n1_rp.txt" in os.listdir("data"):
        lines = open("data/bounds_mod_r_n1_rp.txt", "r").readlines()
        last_line = lines.pop()
        while "r=" not in last_line:
            last_line = lines.pop()
        last_r = int(last_line.split(",")[0].split("=")[1])
        last_rp = int(last_line.split(",")[1].split("=")[1])
        assert last_rp == last_r - 1, "Last r' is not last r - 1! File is corrupted!"
        if last_r >= max_r:
            print("Data already computed!")
            return
    else:
        with open("data/bounds_mod_r_n1_rp.txt", "w") as file:
            file.write("Bounds for n=1\n")

    U_r_rp_k, L_r_rp_k = {}, {}
    for r in range(last_r + 1, max_r + 1):
        if verbose:
            print(f"Counting bounds for n={n}, r={r}")

        U_r_rp_k[r], L_r_rp_k[r] = {}, {}
        for r_prime in range(1, r):
            U_r_rp_k[r][r_prime], L_r_rp_k[r][r_prime] = [0] * r, [0] * r
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                lower, upper = lower - 1, upper + 1  # Open interval adjustment.
                L_r_rp_k[r][r_prime][lower % r] += 1
                U_r_rp_k[r][r_prime][upper % r] += 1

            # Validate the calculations with assertions.
            for k in range(r):
                gcd_r_rp = math.gcd(r_prime, r)
                r_choose_rp = math.comb(r, r_prime)
                if gcd_r_rp == 1:
                    assert L_r_rp_k[r][r_prime][k] == r_choose_rp / r
                    assert U_r_rp_k[r][r_prime][k] == r_choose_rp / r
                else:
                    expected = r_choose_rp / r * gcd_r_rp if k % gcd_r_rp == 0 else 0
                    assert L_r_rp_k[r][r_prime][k] == expected
                    assert U_r_rp_k[r][r_prime][k] == expected

        with open("data/bounds_mod_r_n1_rp.txt", "a") as file:
            for r_prime in range(1, r):
                file.write(f"r={r}, r_prime={r_prime}\n")
                file.write(f"L_k: {L_r_rp_k[r][r_prime]}\n")
                file.write(f"U_k: {U_r_rp_k[r][r_prime]}\n")
                file.write(f"Shifts: {check_shifted_list(L_r_rp_k[r][r_prime], U_r_rp_k[r][r_prime])}\n")

        if verbose:
            for r_prime in range(1, r):
                print(f"r={r}, r_prime={r_prime}")
                print(f"L_k: {L_r_rp_k[r][r_prime]}")
                print(f"U_k: {U_r_rp_k[r][r_prime]}")
                print(f"Shifts: {check_shifted_list(L_r_rp_k[r][r_prime], U_r_rp_k[r][r_prime])}")


def count_ranges_n1(max_r: int, verbose: bool = False) -> None:
    """Count and record the average range for each r_prime for n=1.

    For each rank r from 2 up to max_r, this function computes, for each admissible matrix
    with r_prime from 1 to r-1, the range of possible intercepts (using an open interval adjustment).
    It then computes the average range (divided by r) for each r_prime and appends the result to 
    the CSV file 'data/bounds_mod_r_n1.csv'.

    Args:
        max_r (int): The maximum rank for which to count ranges.
        verbose (bool, optional): If True, prints progress information.
    """
    n = 1

    for r in range(2, max_r + 1):
        if verbose:
            print(f"Counting ranges for n={n}, r={r}")

        R_rp = [0] * (r - 1)
        for r_prime in range(1, r):
            R = 0
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                lower, upper = lower - 1, upper + 1  # Open interval adjustment.
                R += upper - lower
            R_rp[r_prime - 1] = R / r

        with open("data/bounds_mod_r_n1.csv", "a") as file:
            file.write(f"r={r}, R_rp={R_rp}\n")

        if verbose:
            print(f"R_rp={R_rp}")
