import sympy


# I want to simplify as much as possible this reccurrence:
# p(d) = sum_{j=0}^{d} (-1)^{j} * binomial(I_d, j+1) * p(d-j); p(0)=1
# where I_d are variables that depend on d, and C is the binomial coefficient.

# Go case by case, defining the variables I_d as sympy symbols, and then using sympy to simplify the expression.

from sympy import symbols, binomial, Function, Sum, rsolve

from sympy.abc import d, j

from sympy import init_printing

init_printing(use_unicode=True)


# Define the variables I_d as sympy symbols
I = Function("I")

d, j = symbols("d j", integer=True)

# Define the function p as a sympy function
p = Function("p")

# Define the recurrence relation
f = Sum((-1) ** j * binomial(I(d), j + 1) * p(d - j), (j, 0, d))

rsolve(p(d) - f, p(d), {p(0): 1}, domain="QQ", hint="recursive", n=1, simplify=True)
