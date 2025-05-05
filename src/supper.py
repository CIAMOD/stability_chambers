import math
import numpy as np


def M(r: int, rp: int):
    # Matriw of size rpxr where columns represent k and rows represent i[k-1]
    M = [[0 for _ in range(r)] for _ in range(rp)]
    for k in range(1, rp + 1):
        for ik in range(1, r + 1):
            M[k - 1][ik - 1] = k * r - rp * ik

    M = np.array(M)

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


def P_down(r: int, rp: int, k: int, i: int):
    if k == rp:
        return 1

    print(f"r={r}, rp={rp}, k={k}, i={i}")

    p = 0
    for w in range(
        ((rp - k) * r) // rp + i + (1 if (rp - k) * r % rp != 0 else 0), r + 1
    ):
        h = rp - k
        a = rp
        b = r
        p += (a * h - b * h + b * w) / (a * h + b * w) * math.comb(w, h)
    print(f"p={p}")
    return p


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
            # p_down = P_down(r, rp, k, i)
            p_up = P_up_rec(r, rp, k, i)
            Su += v * p_down * p_up
    return Su


def bound_P_down(r: int, rp: int, k: int, i: int):
    # upper_bound = 1

    # for delta in range(1, rp - k):
    #     upper_bound *= r - rp + k - i + 2 + (rp - r) * delta / rp

    # return int(upper_bound)
    return math.comb(r - i, rp - k)


def bound_P_up(r: int, rp: int, k: int, i: int):
    # upper_bound = 1

    # for delta in range(1, k):
    #     upper_bound *= delta * r / rp - delta + 2

    # return int(upper_bound)
    return math.comb(i - 1, k - 1)


def bound_Su(r: int, rp: int):
    # return (r * rp * math.comb(r - 1, rp - 1)) ** 2
    upper_bound = 0
    for k in range(1, rp + 1):
        for i in range(k, (k * r) // rp - (1 if (k * r) % rp == 0 else 0) + 1):
            v = k * r - i * rp
            # upper_bound += v * (r - rp + 2) ** (k - 1) * (k - i + 2) ** (rp - k)
            upper_bound += v * bound_P_down(r, rp, k, i) * bound_P_up(r, rp, k, i)
    return upper_bound


def bound_Su_improved(r: int, rp: int):
    # print(f"r={r}, rp={rp}")
    upper_bound = 0
    for k in range(1, rp + 1):
        for i in range(r - rp):
            # print(f"i={i}, k={k}")
            upper_bound += (
                (k * (r - rp) - i * rp)
                * math.comb(k + i - 1, k - 1)
                * math.comb(r - k - i, rp - k)
            )
    return upper_bound


def bound_Su_sergio(r: int, rp: int):
    if r % rp == 0:
        return (
            rp * (r - rp) * math.comb(r, rp) * (r - rp + 1) * math.gcd(r, rp) / (2 * r)
        )
    else:
        return rp * (r - rp) * math.comb(r, rp)


# print(Su(7, 3))
# print(bound_Su(7, 3))

for r in range(2, 20):
    lbounds = [rp * (r - rp) * r // 2 for rp in range(1, r)]
    lbounds_javi = [math.comb(r, rp) for rp in range(1, r)]
    sus = [Su(r, rp) for rp in range(1, r)]
    bounds = [bound_Su_improved(r, rp) for rp in range(1, r)]
    bounds_javi = [rp * (r - rp) * math.comb(r, rp) for rp in range(1, r)]
    bounds_sergio = [bound_Su_sergio(r, rp) for rp in range(1, r)]

    # print(f"r={r}: {lbounds}")
    print(f"LBOUND r={r}: {lbounds_javi}")
    print(f" REAL  r={r}: {sus}")
    # print(f"r={r}: {bounds}")
    print(f"UBOUND r={r}: {bounds_javi}")
    # print(f"r={r}: {bounds_sergio}")
    # print(f"r={r}: {[round(bounds_javi[i]/sus[i], 4) for i in range(len(sus))]}")
    # print(f"r={r}: {[round(bounds_sergio[i]/sus[i], 4) for i in range(len(sus))]}")
    print()
    # Print the reduced fraction of each element in the list
    # print(
    #     f"r={r}: {[str(bounds_javi[i]//math.gcd(sus[i], bounds_javi[i])) + '/' + str(sus[i] // math.gcd(sus[i], bounds_javi[i])) for i in range(len(sus))]}"
    # )
    # print()

    # assert all([sus[i] <= bounds[i] for i in range(len(sus))]), f"r={r} failed"
    assert all([sus[i] <= bounds_javi[i] for i in range(len(sus))]), f"r={r} failed"
    assert all([sus[i] <= bounds_sergio[i] for i in range(len(sus))]), f"r={r} failed"
    assert (
        all([sus[i] >= lbounds_javi[i] for i in range(len(sus))]) or r == 2
    ), f"r={r} failed"
    assert all([sus[i] >= lbounds[i] for i in range(len(sus))]), f"r={r} failed"
