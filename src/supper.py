import itertools
import math

import numpy as np

from utils import count_planes_efficient


def V(r: int, rp: int):
    # Matrix of size rpxr where columns represent k and rows represent i[k-1]
    V = [[0 for _ in range(r)] for _ in range(rp)]
    for k in range(1, rp + 1):
        for ik in range(1, r + 1):
            V[k - 1][ik - 1] = k * r - rp * ik

    V = np.array(V)

    return V


def get_interval_down(r: int, rp: int, k: int, i: int, delta: int):
    if delta == 0:
        return i, i
    correction = 1 if (delta * r) % rp != 0 else 0
    a = math.floor((delta * r + i * rp) / rp) + correction
    b = r - rp + k + delta
    return a, b


def P_down_rec(r: int, rp: int, k: int, i: int):
    p_d = [0] * (rp - k + 1)
    p_d[0] = 1

    for delta in range(1, rp - k + 1):
        ad, bd = get_interval_down(r, rp, k, i, delta)
        for j in range(delta):
            p_d[delta] += (-1) ** j * math.comb(bd - ad + 1, j + 1) * p_d[delta - j - 1]

    return p_d[-1]


def get_interval_up(r: int, rp: int, k: int, i: int, delta: int):
    if delta == 0:
        return i, i
    a = math.floor((-delta * r + i * rp) / rp) + 1
    a = max(a, k - delta)
    b = i - delta
    return a, b


def P_up_rec(r: int, rp: int, k: int, i: int):
    p_u = [0] * k
    p_u[0] = 1

    for delta in range(1, k):
        ai, bi = get_interval_up(r, rp, k, i, delta)
        p_u[delta] = p_u[delta - 1] * (bi - ai + 1)

        for j in range(1, delta):
            aimj, _ = get_interval_up(r, rp, k, i, delta - j)
            nj = bi - aimj + 1
            s = (-1) ** j
            p_u[delta] += s * math.comb(nj + j, j + 1) * p_u[delta - j - 1]

    return p_u[-1]


def Su(r: int, rp: int):
    Su = 0
    for k in range(1, rp + 1):
        for i in range(k, (k * r) // rp - (1 if (k * r) % rp == 0 else 0) + 1):
            v = k * r - i * rp
            p_down = P_down_rec(r, rp, k, i)
            p_up = P_up_rec(r, rp, k, i)
            Su += v * p_down * p_up
    return Su


def calculate_ground_truth(r, r_prime):
    """
    Computes S_{r,r'} using the original definition:
    Sum of 2 * max(kr - i_k * r') for all tuples.
    """
    Su = 0
    # Iterate over all combinations of indices (1-based)
    for indices in itertools.combinations(range(1, r + 1), r_prime):
        Su += max(k * r - i_k * r_prime for k, i_k in enumerate(indices, start=1))

    return Su


def check_Su_recurrence(r_max: int):
    """
    Check that the recurrence relations hold for all r and r' up to r_max.
    """
    for r in range(2, r_max + 1):
        for r_prime in range(1, r):
            su_recurrence = Su(r, r_prime)
            su_ground_truth = calculate_ground_truth(r, r_prime)
            assert su_recurrence == su_ground_truth, (
                f"Mismatch for r={r}, r'={r_prime}: {su_recurrence} != {su_ground_truth}"
            )
    print(f"All recurrence checks passed up to r={r_max}.")


def print_Su_bounds():
    for r in range(2, 100):
        lbounds_conjecture = [
            (r - math.gcd(r, rp)) * math.comb(r, rp) for rp in range(1, r)
        ]
        # lbounds_javi = [(r - rp) * math.comb(r, rp) for rp in range(1, r)]
        sus = [2 * Su(r, rp) for rp in range(1, r)]
        ubounds_sergio = [rp * (r - rp) * math.comb(r, rp) for rp in range(1, r)]

        print(f"LBOUND r={r}: {lbounds_conjecture}")
        # print(f"LBOUND r={r}: {lbounds_javi}")
        print(f" REAL  r={r}: {sus}")
        print(f"UBOUND r={r}: {ubounds_sergio}")
        print()
        assert all(
            lb <= su <= ub
            for lb, su, ub in zip(lbounds_conjecture, sus, ubounds_sergio)
        ), f"Bounds not satisfied for r={r}"


MODULI_PLANES = {
    1: {2: 0, 3: 1, 4: 3, 5: 11, 6: 21, 7: 65, 8: 129, 9: 307, 10: 631, 11: 1539},
    2: {2: 1, 3: 9, 4: 41, 5: 215, 6: 799, 7: 3927, 8: 15049, 9: 65403, 10: 254621},
    3: {2: 4, 3: 45, 4: 344, 5: 3075, 6: 21379, 7: 186837, 8: 1354856, 9: 11062215},
    4: {2: 12, 3: 189, 4: 2540, 5: 39875, 6: 515229, 7: 8200787, 8: 112008812},
    5: {2: 32, 3: 729, 4: 17840, 5: 491875, 6: 11827979, 7: 345458281},
    6: {2: 80, 3: 2673, 4: 122384, 5: 5871875, 6: 264528629},
    7: {2: 192, 3: 9477, 4: 828416, 5: 68421875},
    8: {2: 448, 3: 32805, 4: 5555648, 5: 782421875},
}

CHAMBERS = {
    1: {2: 1, 3: 2, 4: 4, 5: 14, 6: 80, 7: 1296, 8: 76724, 9: 20258330},
    2: {2: 2, 3: 12, 4: 640, 5: 4748330},
    3: {2: 5, 3: 720, 4: 1984886},
    4: {2: 24, 3: 4868610},
    5: {2: 409},
    6: {2: 31916},
    7: {2: 10834621},
}


def num_facets(n: int, r: int):
    """Returns the number of facets of the product of n simplices of dimension r-1."""
    return n * r


def zavlasky_ubound(n: int, r: int):
    """Returns Zavlasky's upper bound on the number of chambers."""
    # mplanes = MODULI_PLANES.get(n, {}).get(r, None)
    mplanes = count_planes_efficient(n, r)
    dim = n * (r - 1)
    return sum(math.comb(mplanes, k) for k in range(dim + 1))


def javis_ubound(n: int, r: int):
    """Returns Javi's upper bound on the number of chambers."""
    nfacets = num_facets(n, r)
    mplanes = count_planes_efficient(n, r)
    return (mplanes + 1) * math.factorial(nfacets) + sum(
        math.comb(mplanes - 1, i) * math.factorial(nfacets) // math.factorial(i + 2)
        for i in range(nfacets - 1)
    )


def print_chamber_bounds():
    """
    Comparing Javi's new chamber bounds given n and r. (uses number of planes and facets of simplex)
    """
    for n in range(1, 5):
        for r in range(2, 15):
            try:
                javis_bound = javis_ubound(n, r)
                zavlasky_bound = zavlasky_ubound(n, r)
                print(
                    f"n={n}, r={r}: Ratio={javis_bound / zavlasky_bound:.3f}"
                    + ("\tBETTER" if javis_bound < zavlasky_bound else "")
                )
            except ValueError as e:
                print(e)
    # for n in range(1, 8):
    #     for r in range(2, 10):
    #         try:
    #             javis_bound = javis_ubound(n, r)
    #             zavlasky_bound = zavlasky_ubound(n, r)
    #             real_chambers = CHAMBERS.get(n, {}).get(r, None)
    #             if real_chambers is not None:
    #                 print(
    #                     f"n={n}, r={r}: Javi's bound = {javis_bound}, Zavlasky's bound = {zavlasky_bound}, Real chambers = {real_chambers}"
    #                     + ("\tBETTER" if javis_bound < zavlasky_bound else "")
    #                 )
    #                 assert real_chambers <= javis_bound, (
    #                     f"Javi's bound not satisfied for n={n}, r={r}"
    #                 )
    #                 assert real_chambers <= zavlasky_bound, (
    #                     f"Zavlasky's bound not satisfied for n={n}, r={r}"
    #                 )
    #         except ValueError as e:
    #             print(e)


if __name__ == "__main__":
    # check_Su_recurrence(20)
    # print_Su_bounds()
    print_chamber_bounds()
