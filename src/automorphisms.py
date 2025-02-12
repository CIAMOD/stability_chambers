import json

try:
    from src.transformations import (
        generate_all_d0_transformations,
        basic_transformation,
    )
except ImportError:
    from transformations import (
        generate_all_d0_transformations,
        basic_transformation,
    )

for t in generate_all_d0_transformations(n=3, r=2):
    print(t)
