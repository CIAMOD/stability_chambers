# Algorithm to approximate integer fraction given decimal using continued fractions.


def approx_fraction(x, precision=1e-4):
    """
    Approximate the fraction of a decimal number using continued fractions.
    1. Take the integer part (100) away. Now you get 100.227273 = 100 + 0.227273.
    2. Invert 0.227273 to get 4.39999 (4.4?).
    3. Repeat step 1 until you are satisfied with the error.
    """

    # Initialize the variables.
    integer_parts = []

    # Get the integer part.
    integer_part = int(x)
    x -= integer_part

    # Get the first integer part.
    integer_parts.append(integer_part)

    # Get the next integer parts.
    while abs(x - int(x)) > precision:
        x = 1 / (x - int(x))
        integer_parts.append(int(x))

    # Get the fraction.
    numerator, denominator = 1, integer_parts[-1]
    for i in range(len(integer_parts) - 2, -1, -1):
        numerator, denominator = denominator, integer_parts[i] * denominator + numerator

    numerator, denominator = denominator, numerator

    return numerator, denominator


# Test the function.
print(approx_fraction(5.000000000e-01))
