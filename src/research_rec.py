def S(r, rp):
    if r == 0:
        return 0
    elif rp == 0:
        print(r, rp)
        print(rp * (r - rp))
        return rp * (r - rp)
    else:
        # return 2 * sum(S(r // 2, k) for k in range(rp))
        s = 0
        for k in range(rp):
            s2 = S(r // 2, k)
            print(f"S({r//2}, {k})={s2}")
            s += s2
        if r % 2 == 0:
            return 2 * s
        for k in range(rp):
            s2 = S(r // 2 + 1, k)
            print(f"S({r//2+1}, {k})={s2}")
            s += s2
        return s


print(S(7, 3))
