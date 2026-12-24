"""CMA-ES restarted with a doubled population, on a cost with many local minima.

A run follows one distribution into one basin. A larger population ranks more points per
generation and is less easily caught, so each restart doubles it and the best run is kept.
The cost is the Rastrigin function: its minimum is 0 at the origin, surrounded by local
minima near the other points with integer coordinates.
"""

import math

import qcore


def rastrigin(x):
    return sum(v * v + 10.0 * (1.0 - math.cos(2.0 * math.pi * v)) for v in x)


start = [2.0, 2.0, 2.0, 2.0]
best = None
population = 8  # the default for 4 parameters
for restart in range(5):
    result = qcore.minimize(
        rastrigin, start, method="cma_es", initial_step=2.0, population=population, seed=restart
    )
    print(f"population {population:3}: {result.value:.6f} after {result.evaluations} evaluations")
    if best is None or result.value < best.value:
        best = result
    population *= 2

print(f"best value: {best.value:.6f}")
