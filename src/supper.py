import math
import numpy as np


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


if __name__ == "__main__":
    for r in range(2, 20):
        lbounds_conjecture = [
            (r - math.gcd(r, rp)) * math.comb(r, rp) // 2 for rp in range(1, r)
        ]
        lbounds_javi = [(r - rp) * math.comb(r, rp) // 2 for rp in range(1, r)]
        sus = [Su(r, rp) for rp in range(1, r)]
        ubounds_sergio = [rp * (r - rp) * math.comb(r, rp) // 2 for rp in range(1, r)]

        print(f"LBOUND r={r}: {lbounds_conjecture}")
        print(f"LBOUND r={r}: {lbounds_javi}")
        print(f" REAL  r={r}: {sus}")
        print(f"UBOUND r={r}: {ubounds_sergio}")
        print()
