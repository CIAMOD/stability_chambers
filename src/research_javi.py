import itertools
import math

import numpy as np


def generate_indices(r: int, rp: int):
    """
    All possible from r choose rp indexes
    """
    return itertools.combinations(range(1, r + 1), rp)


def P(r: int, rp: int):
    """
    All possible from r choose rp indexes
    """

    # Matrix of size rpxr where columns represent k and rows represent i[k-1]
    M = [[0 for _ in range(r)] for _ in range(rp)]
    for k in range(1, rp + 1):
        for ik in range(1, r + 1):
            M[k - 1][ik - 1] = k * r - rp * ik

    M = np.array(M)

    # print(f"Matrix M:")
    # print(M)
    # print(M.T @ M)
    # print(M @ M.T)
    # Extract eigenvalues
    # print(np.linalg.eig(M @ M.T)[0])
    # print(np.linalg.eig(M.T @ M)[0])
    # input()

    # print(f"r={r}, rp={rp}")
    vdict = {}
    Su = 0
    for i in generate_indices(r, rp):
        # print(f"i={i}")
        u = 0
        for k in range(1, rp + 1):
            # print(f"k={k}, i[k]={i[k-1]}, k*r-rp*i[k]={k*r-rp*i[k-1]}")
            u = max(u, k * r - rp * i[k - 1], 0)
        vdict[u] = vdict.get(u, 0) + 1
        Su += u

    # print(f"vdict={vdict}")
    # print(f"Su={Su}")
    # input()

    P = np.zeros((rp, r))
    for k in range(1, rp + 1):
        for i in range(1, r + 1):
            P[k - 1, i - 1] = vdict.get(k * r - rp * i, 0)

    print(f"Matrix P:")
    print(P.astype(int))

    # P * M scalar product
    print(np.sum(P * M).astype(int))

    return Su


# def p(delta, a, b, r, rp, k, ik):
#     if k + delta == rp:
#         return 1
#     elif a > b:
#         return 0
#     new_a = min(a + 1, (delta * r + rp - r % rp) // rp)
#     new_b = r - rp + k + delta
#     return sum(p(delta + 1, new_a, new_b, r, rp, k, ik) for l in range(a, b + 1))


def T_down(k: int, i: int, r: int, rp: int):
    print("T_down")
    print(f"k={k}, i={i}, r={r}, rp={rp}, v={k * r - i * rp}")
    p = 1
    for delta in range(1, rp - k + 1):
        correction = 1 if (delta * r) % rp != 0 else 0
        a = math.floor((delta * r + i * rp) / rp) + correction
        b = r - rp + k + delta
        print(f"delta={delta}, a={a}, b={b}, b-a+1={b-a+1}")
        p *= b - a + 1
    return p


def T_up(k: int, i: int, r: int, rp: int):
    # print("T_up")
    # print(f"k={k}, i={i}, r={r}, rp={rp}, v={k * r - i * rp}")
    p = 1
    for delta in range(1, k):
        a = math.floor((-delta * r + i * rp) / rp) + 1
        a = max(a, k - delta)
        b = i - delta
        # print(f"delta={delta}, a={a}, b={b}, b-a+1={b-a+1}")
        p *= b - a + 1
    return p


def P_down(r: int, rp: int, k: int, i: int):
    pt = T_down(k, i, r, rp)
    # pb = 0
    # for delta in range(1, rp - k):
    #     correction = 1 if (delta * r) % rp != 0 else 0
    #     a1 = math.floor((delta * r + i * rp) / rp) + correction
    #     b1 = r - rp + k + delta
    #     correction = 1 if ((delta + 1) * r) % rp != 0 else 0
    #     a2 = math.floor(((delta + 1) * r + i * rp) / rp) + correction
    #     b2 = r - rp + k + delta + 1
    #     n = b1 - a2 + 1
    #     num = pt * n * (n + 1) // 2
    #     den = (b1 - a1 + 1) * (b2 - a2 + 1)
    #     # print(
    #     #     f"delta={delta}, a1={a1}, b1={b1}, a2={a2}, b2={b2}, n={n}, num={num}, den={den}"
    #     # )
    #     pb += num // den
    pb = 1
    for delta in range(1, rp - k):
        b1 = r - rp + k + delta
        correction = 1 if ((delta + 1) * r) % rp != 0 else 0
        a2 = math.floor(((delta + 1) * r + i * rp) / rp) + correction
        n = b1 - a2 + 1
        im = n * (n + 1) // 2
        print(f"d={delta}, a2={a2}, b1={b1}, im={im}")
        if im == 0:
            print(f"skipping")
            continue
        pb *= im + 1
    print(f"pt={pt}, pb={pb}")
    return pt - pb


def P_up(r: int, rp: int, k: int, i: int):
    pt = T_up(k, i, r, rp)
    pb = 0
    for delta in range(1, k - 1):
        a1 = math.floor((-delta * r + i * rp) / rp) + 1
        a1 = max(a1, k - delta)
        b1 = i - delta
        a2 = math.floor(-((delta + 1) * r - i * rp) / rp) + 1
        a2 = max(a2, k - delta - 1)
        b2 = i - delta - 1
        n = b2 - a1 + 1
        num = pt * n * (n + 1) // 2
        den = (b1 - a1 + 1) * (b2 - a2 + 1)
        # print(
        #     f"delta={delta}, a1={a1}, b1={b1}, a2={a2}, b2={b2}, n={n}, num={num}, den={den}"
        # )
        pb += num // den
    return pt - pb


def get_interval_down(r: int, rp: int, k: int, i: int, delta: int):
    correction = 1 if (delta * r) % rp != 0 else 0
    a = math.floor((delta * r + i * rp) / rp) + correction
    b = r - rp + k + delta
    return a, b


def P_down_rec(r: int, rp: int, k: int, i: int):
    if k == rp:
        return 1

    p_d = [0] * (rp - k + 1)
    p_d[0] = 1

    for delta in range(1, rp - k + 1):
        ad, bd = get_interval_down(r, rp, k, i, delta)
        for j in range(delta):
            s = (-1) ** j
            Id = bd - ad + 1
            p_d[delta] += s * math.comb(Id, j + 1) * p_d[delta - 1 - j]

    return p_d[-1]


def get_interval_up(r: int, rp: int, k: int, i: int, delta: int):
    a = math.floor((-delta * r) / rp) + i + 1
    a = max(a, k - delta)
    b = i - delta
    return a, b


def P_up_rec(r: int, rp: int, k: int, i: int):
    if k == 1:
        return 1

    p_u = [0] * k
    p_u[0] = 1

    for delta in range(1, k):
        ad, bd = get_interval_up(r, rp, k, i, delta)
        for j in range(delta):
            Id = bd - ad + 1
            s = (-1) ** j
            p_u[delta] += s * math.comb(Id, j + 1) * p_u[delta - j - 1]

        # if k == 6 and i == 9:
        #     print(f"delta={delta}, ai={ai}, bi={bi}, ni={ni}, ne={ne}")
        #     print(
        #         f"{p_u[delta-1]} * {bi-ai+1} - {math.comb(ni+1, 2)} * {p_u[delta-2]} + {math.comb(ne+2, 3)} * {p_u[delta-3]} = {p_u[delta]}"
        #     )

    # if k == 6 and i == 9:
    #     print(f"p_u={p_u}")

    return p_u[-1]


def Su(r: int, rp: int):
    # Matrix of size rpxr where columns represent k and rows represent i[k-1]
    M = [[0 for _ in range(r)] for _ in range(rp)]
    for k in range(1, rp + 1):
        for ik in range(1, r + 1):
            M[k - 1][ik - 1] = k * r - rp * ik

    M = np.array(M)

    # print(f"Matrix M:")
    # print(M)

    # print(f"r={r}, rp={rp}")
    # print()
    Su = 0
    for k in range(1, rp + 1):
        for i in range(k, (k * r) // rp - (1 if (k * r) % rp == 0 else 0) + 1):
            v = k * r - i * rp
            # p_down = P_down(r, rp, k, i)
            p_down = P_down_rec(r, rp, k, i)
            # p_up = P_up(r, rp, k, i)
            p_up = P_up_rec(r, rp, k, i)
            # print(
            #     f"k={k}, i={i}, k*r-rp*i={k*r-rp*i}, p_down={p_down}, p_up={p_up}, p={p_down*p_up}"
            # )
            Su += v * p_down * p_up

    # print(f"Su={Su}")
    return Su


# r, rp = 17, 6
# r, rp = 16, 9
# r, rp = 7, 3

# for delta in range(1, rp):
#     a, b = get_interval_down(r, rp, 1, 1, delta)
#     print(f"delta={delta}, a={a}, b={b}, b-a+1={b-a+1}")

# P(r, rp)
# Su(r, rp)

for r in range(2, 20):
    print(f"r={r}: {[Su(r, rp) for rp in range(1, r)]}")
