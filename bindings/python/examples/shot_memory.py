"""Every shot's bits, in clbit order, with run(..., memory=True)."""

import qcore

c = qcore.Circuit(3, 3)
c.h(0)
c.cx(0, 1)
c.x(2)
c.measure_all()

counts, bits = qcore.run(c, 6, seed=1, memory=True)
print(bits.shape, bits.dtype)  # (shots, clbits)
print(bits)  # row s = shot s; column i = clbit i (not reversed)
print("parity of clbits 0 and 1 per shot:", bits[:, 0] ^ bits[:, 1])
print("same counts as without memory:", counts == qcore.run(c, 6, seed=1))
