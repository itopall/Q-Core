"""Simon's algorithm: find the hidden string of a two-to-one function."""

import qcore

n = 4
secret = 0b1011  # f(x) = f(x XOR secret); the algorithm never sees this number

circuit = qcore.simon(n, secret)  # inputs are qubits 0..n, outputs n..2n
for q in range(n):
    circuit.measure(q, q)  # read the input register only

# Each shot gives a string y with y . secret = 0 (mod 2). Keep the distinct non-zero
# ones until they pin the secret down.
samples = []
found = None
for seed in range(1, 20):
    outcome = int(next(iter(qcore.run(circuit, 1, seed=seed))), 2)
    if outcome != 0 and outcome not in samples:
        samples.append(outcome)
    found = qcore.simon_recover(n, samples)
    if found is not None:
        break

print("samples:", [format(s, f"0{n}b") for s in samples])
print("recovered:", format(found, f"0{n}b"), "expected:", format(secret, f"0{n}b"))

# Too few samples do not determine the secret.
print("after one sample:", qcore.simon_recover(n, samples[:1]))

try:
    qcore.simon(n, 0)  # a zero secret would make f one-to-one
except ValueError as err:
    print("ValueError:", err)
