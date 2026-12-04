"""Parametric circuits: build once, bind many times."""

import math

import qcore

theta = qcore.Param(0)  # the angle values[0] once bound
c = qcore.Circuit(1)
c.ry(theta, 0)
c.rz(-0.5 * qcore.Param(1), 0)  # a scaled parameter: -0.5 * values[1]
print("parameters:", c.num_params)

for value in (0.0, math.pi / 2, math.pi):
    bound = c.bind([value, 0.3])
    p1 = qcore.expectation(bound, [("I", 0.5), ("Z", -0.5)])  # P(1) = (1 - <Z>) / 2
    print(f"theta = {value:.4f}: P(1) = {p1:.4f}")
