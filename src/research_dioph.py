# Find the minimum solution of a linear Diophantine equation
def extended_gcd(a, b):
    if b == 0:
        return a, 1, 0
    else:
        d, x, y = extended_gcd(b, a % b)
        return d, y, x - y * (a // b)


def diophantine(a, b, c):
    d, u, v = extended_gcd(a, b)
    print(f"{d=}, {u=}, {v=}")
    if c % d == 0:
        x = u * c // d
        y = v * c // d
        return x, y
    else:
        return None


def number_of_solutions(a, b, c):
    """
    a=r'>0, b=r'-r<0, c=m*gcd(r,r')+m'*r
    """
    print(f"{a=}, {b=}, {c=}")
    x0, y0 = diophantine(a, b, c)
    d, _, _ = extended_gcd(a, b)
    # Find number of solutions meeting the following conditions:
    # x >= 0, y >= 0, x <= -b=(r-r'), y <= a=r'
    # x = x0 + k * b / d
    # y = y0 - k * a / d
    print(f"x={x0} + k * {b//d}")
    print(f"y={y0} - k * {a//d}")

    for k in range(-100, 100):
        x = x0 + k * b // d
        y = y0 - k * a // d
        if x >= 0 and y >= 0 and x <= -b and y <= a:
            print(f"\t {k=}: x={x}, y={y}")


print(number_of_solutions(4, -4, 12))  # 2
