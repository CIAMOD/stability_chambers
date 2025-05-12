import math
import numpy as np


def M(r: int, rp: int):
    M = np.zeros((rp, r), dtype=int)
    for k in range(1, rp + 1):
        for i in range(1, r + 1):
            v = k * r - i * rp
            if v < 0:
                continue
            M[k - 1][i - 1] = v
    return M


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


def Su_ground_truth(r: int, rp: int):
    from utils import (
        generate_admissible_matrices_fixed_r_prime,
        get_plane_intercept_bounds,
    )

    Su = 0
    for n_ in generate_admissible_matrices_fixed_r_prime(1, r, rp):
        _, u = get_plane_intercept_bounds(rp - r * n_)
        Su += u
    return Su


def Su(r: int, rp: int):
    Su = 0
    for k in range(1, rp + 1):
        for i in range(k, (k * r) // rp - (1 if (k * r) % rp == 0 else 0) + 1):
            v = k * r - i * rp
            p_down = P_down_rec(r, rp, k, i)
            p_up = P_up_rec(r, rp, k, i)
            Su += v * p_down * p_up
    return Su


def lbound_Su_sergio(r: int, rp: int):
    """
    Since u-l>=min(r',r-r')
    """
    return (math.comb(r, rp) * (r - rp) - (r - 2 * rp) * math.comb(r - 1, rp)) // 2
    # return math.comb(r, rp) * r // 4


def ubound_Su_javi(r: int, rp: int):
    """
    Upper bound for Su(r, rp) based on u=max_k k*r-r'*ik < max_k k*(r-r') = r'(r-r') and
    """
    return rp * (r - rp) * math.comb(r, rp)


for r in range(2, 20):
    lbounds_sergio = [lbound_Su_sergio(r, rp) for rp in range(1, r)]
    lbounds_sergio2 = [math.comb(r, rp) * max(rp, r - rp) // 2 for rp in range(1, r)]
    lbounds_javi = [math.comb(r, rp) * (r - rp) // 2 for rp in range(1, r)]
    sus_gt = [Su_ground_truth(r, rp) for rp in range(1, r)]
    sus = [Su(r, rp) for rp in range(1, r)]
    ubounds_javi = [rp * (r - rp) * math.comb(r, rp) for rp in range(1, r)]

    print(f"LBOUND r={r}: {lbounds_sergio}")
    print(f"LBOUND2r={r}: {lbounds_sergio2}")
    print(f"LBOUNDJr={r}: {lbounds_javi}")
    # print(f" GT    r={r}: {sus_gt}")
    print(f" REAL  r={r}: {sus}")
    print(f"UBOUND r={r}: {ubounds_javi}")
    print()

    # assert all([sus[i] >= lbounds_sergio[i] for i in range(len(sus))]), f"r={r} failed"
    # assert all([sus[i] <= ubounds_javi[i] for i in range(len(sus))]), f"r={r} failed"
