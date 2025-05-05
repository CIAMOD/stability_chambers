import itertools
import numpy as np

r = 8
rp = 4

for k in range(1, rp + 1):
    for delta in range(0, (k * (r - rp)) // rp + 1):
        print("k:", k, "delta:", delta, "v:", k * r - (k + delta) * rp)

print("Number of combinations:", r, "choose", rp, "=", np.math.comb(r, rp))

vdict = {}
combdict = {}
k = np.arange(1, rp + 1)
total = 0
for comb in itertools.combinations(range(1, r + 1), rp):
    # print(comb)
    u_n = np.max(k * r - np.array(comb) * rp)
    # print(k * r - np.array(comb) * rp)
    # print(u_n, "<", rp * (r - rp))
    total += u_n
    vdict[u_n] = vdict.get(u_n, 0) + 1
    combdict[u_n] = combdict.get(u_n, []) + [comb]
    # print(total)
print("Total:", total)
print("Bound:", rp * (r - rp) * np.math.comb(r, rp) / 2)

# print("vdict:", vdict)
for k, v in vdict.items():
    print("v:", k, " (x" + str(v) + ")")
    print(combdict[k])
