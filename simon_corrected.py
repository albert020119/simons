from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
import numpy as np


def simon_oracle(s):
    """
    Simple Simon oracle: write f(x) = x & (~s) into the output register.
    This guarantees f(x) = f(x XOR s) because bits where s has 1 are dropped.
    Maps |x>|0> -> |x>|f(x)>
    """
    n = len(s)
    qc = QuantumCircuit(2 * n, name="simon_oracle")

    for i in range(n):
        if s[i] == '0':
            qc.cx(i, n + i)

    return qc


def simon_oracle_random(s, seed=0):
    """
    Build a reversible oracle implementing a random 2-to-1 function with the
    Simon property f(x) = f(x XOR s). For small n this constructs a mapping
    x -> y and writes y into the output register controlled on the input.
    This produces good sampling behavior for testing the algorithm.
    """
    import random

    n = len(s)
    rng = random.Random(seed)
    f = {}
    used = set()
    s_int = int(s, 2)
    for x in range(2 ** n):
        if x in used:
            continue
        y = rng.randrange(2 ** n)
        f[x] = y
        x_xor = x ^ s_int
        f[x_xor] = y
        used.add(x)
        used.add(x_xor)

    qc = QuantumCircuit(2 * n, name="simon_oracle_random")

    # For each mapping, write y into output controlled on input == x
    for x, y in f.items():
        x_bits = format(x, f"0{n}b")
        y_bits = format(y, f"0{n}b")

        # Invert controls where x bit is 0
        invert_idxs = [i for i, bit in enumerate(x_bits) if bit == '0']
        for i in invert_idxs:
            qc.x(i)

        controls = list(range(n))
        # For each output bit set in y, apply a (multi-)controlled X
        for j, bit in enumerate(y_bits):
            if bit == '1':
                try:
                    qc.mcx(controls, n + j)
                except Exception:
                    # Fallback for environments without mcx decomposition support
                    # (not fully general but workable for small n)
                    for c in controls:
                        qc.cx(c, n + j)

        # Undo control inversions
        for i in invert_idxs:
            qc.x(i)

    return qc


def simon_circuit(s, use_random_oracle=True, seed=0):
    n = len(s)
    qc = QuantumCircuit(2 * n, n)

    # Hadamards on input register
    qc.h(list(range(n)))

    # Oracle
    if use_random_oracle:
        oracle = simon_oracle_random(s, seed=seed)
    else:
        oracle = simon_oracle(s)
    qc.compose(oracle, qubits=list(range(2 * n)), inplace=True)

    # Hadamards again on input
    qc.h(list(range(n)))

    # Measure input register
    qc.measure(list(range(n)), list(range(n)))

    return qc


def recover_s(measurements, n):
    """Recover s by finding a non-zero vector orthogonal to all measured x's (mod 2).
    measurements: iterable of bitstring outcomes as returned by Qiskit (msb->lsb),
    note Qiskit strings present qubit-0 as the rightmost character, so we reverse.
    """
    eqs = []
    for b in measurements:
        if len(b) != n:
            continue
        rb = b[::-1]
        eqs.append([int(ch) for ch in rb])

    if len(eqs) == 0:
        return None

    A = np.array(eqs) % 2

    # Brute-force over candidates (skip zero)
    for cand in range(1, 2 ** n):
        s_c = np.array(list(map(int, format(cand, f"0{n}b"))))
        if np.all((A @ s_c) % 2 == 0):
            return s_c
    return None


if __name__ == '__main__':
    # Quick self-test
    secret_s = '10111'
    n = len(secret_s)

    qc = simon_circuit(secret_s, use_random_oracle=True, seed=0)
    simulator = AerSimulator()
    circ = transpile(qc, simulator)

    # Single large-shot run to collect distinct measurement samples
    shots = 4096
    res = simulator.run(circ, shots=shots).result()
    counts = res.get_counts(circ)

    print('Secret:', secret_s)
    print('Unique measurements collected:', sorted(counts.keys()))

    rec = recover_s(counts.keys(), n)
    print('Recovered (bits array):', rec)
    if rec is not None:
        rec_str = ''.join(map(str, rec))
        print('Recovered string:', rec_str)
        print('Match:', rec_str == secret_s)
    else:
        print('Recovered: None')
