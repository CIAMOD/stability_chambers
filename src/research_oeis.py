import math


def S_r_rp(r, rp):
    print(f"{r=}, {rp=}")
    s = 0
    for k in range(r - rp):
        for l in range(rp):
            # print(f"{k=}, {l=}, {2 ** (r - 2 - k - l)}, {math.comb(k + l, k)}")
            # print(f"{k=}, {l=}, 2**{(r - 2 - k - l)} * {math.comb(k + l, k)}")
            # s += 2 ** (r - 2 - k - l) * math.comb(k + l, k)
            # s += 2 ** (2 * (rp - 1) - k - l) * math.comb(k + l, k)
            # s += 2 ** (m - 2) * math.comb(k + l, k)

            m = r - (k + l)
            t = 0
            for i in range(m + 1):
                t += math.comb(m, i)
            s += t * math.comb(k + l, k) / 4
            print(
                f"{m=}, {k=}, {l=}, {t * math.comb(k + l, k) / 4}, {t/4}, {math.comb(k + l, k)}"
            )

            # s += m * math.comb(r, r - rp + 1) * math.comb(k + l, k)
            # print(
            #     f"{m=}, {k=}, {l=}, {math.comb(r, r - rp + 1)}, {math.comb(k + l, k)}"
            # )

    return s


def S_r_rp(r, rp):
    # print(f"{r=}, {rp=}")
    s = 0
    # sort tuples k,j by k+j
    # kj = [(k, j) for k in range(1, r - rp + 1) for j in range(1, rp + 1)]
    # kj.sort(key=lambda x: x[0] + x[1])
    for k in range(1, r - rp + 1):
        for j in range(1, rp + 1):
            # for k, j in kj:
            s += math.comb(rp, j) * math.comb(r - rp, k) * min(j, k)
            # print(
            #     f"{k=}, {j=}, {math.comb(rp, j) * math.comb(r - rp, k) * min(j, k)}, {math.comb(rp, j)}, {math.comb(r - rp, k)}"
            # )
    return s


# def S_r_rp(r, rp, ans=None):
#     print(f"{r=}, {rp=}")
#     keys = [(k, l) for k in range(1, rp + 1) for l in range(1, r - rp + 1)]
#     values = []
#     s = 0
#     for k in range(1, rp + 1):
#         for l in range(1, r - rp + 1):
#             values.append(math.comb(rp, k) * math.comb(r - rp, l) * min(l, k))
#             s += math.comb(rp, k) * math.comb(r - rp, l) * min(l, k)
#             # print(
#             #     f"{k=}, {l=}, {min(l,k)}, {math.comb(rp, k)}, {math.comb(r - rp, l)}, {math.comb(rp, k) * math.comb(r - rp, l) * min(l, k)}"
#             # )

#     if ans is not None:
#         # Find all 2^len(values) combinations of values that sum to ans
#         combinations = []
#         for i in range(1, 2 ** len(values)):
#             t = []
#             for j in range(len(values)):
#                 if i & (1 << j):
#                     t.append((keys[j], values[j]))
#             if sum([v for _, v in t]) == ans:
#                 # print([k for k, _ in t])
#                 combinations.append(t)

#         combinations.sort(key=lambda x: -len(x))
#         for c in combinations[:100]:
#             print([k for k, _ in c])

#     return s


data = {
    2: [1],
    3: [3, 3],
    4: [6, 10, 6],
    5: [10, 25, 25, 10],
    6: [15, 48, 66, 48, 15],
    7: [21, 84, 154, 154, 84, 21],
    8: [28, 132, 300, 372, 300, 132, 28],
    9: [36, 198, 522, 837, 837, 522, 198, 36],
    10: [45, 280, 870, 1630, 1930, 1630, 870, 280, 45],
    11: [55, 385, 1353, 2937, 4246, 4246, 2937, 1353, 385, 55],
    12: [66, 510, 1998, 4896, 8316, 9516, 8316, 4896, 1998, 510, 66],
    13: [78, 663, 2886, 7956, 15158, 20618, 20618, 15158, 7956, 2886, 663, 78],
}

for r in range(2, 11):
    print(f"{r=}")
    print([S_r_rp(r, rp) for rp in range(1, r)])
# r = 7
# print([S_r_rp(r, rp, ans=data[r][rp - 1]) for rp in range(1, r)])
# print(data[r])
