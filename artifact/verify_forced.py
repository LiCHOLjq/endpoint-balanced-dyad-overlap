"""Exhaustively verify the compiled per-dyad certificate on small inputs."""
import argparse
import itertools
import json
import random
import subprocess
from pathlib import Path


def enumerate_minority(left, right, edges):
    sender = [0] * left
    recipient = [0] * right
    for s, t, w in edges:
        sender[s] += w
        recipient[t] += w
    minority = [w for _, _, w in edges]
    witnesses = 0
    half = sum(sender) // 2
    for x in itertools.product(*(range(w + 1) for _, _, w in edges)):
        if sum(x) != half:
            continue
        a, b = [0] * left, [0] * right
        for (s, t, _), amount in zip(edges, x):
            a[s] += amount
            b[t] += amount
        if any(abs(2 * p - d) > 1 for p, d in zip(a + b, sender + recipient)):
            continue
        witnesses += 1
        for i, (_, _, w) in enumerate(edges):
            minority[i] = min(minority[i], x[i], w - x[i])
    assert witnesses, (left, right, edges)
    return minority


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--random-cases", type=int, default=160)
    args = parser.parse_args()
    rng = random.Random(561289)
    cases = []
    for ws in itertools.product(range(4), repeat=4):
        cases.append((2, 2, [(s, t, ws[2*s+t]) for s in range(2)
                             for t in range(2) if ws[2*s+t]]))
    for _ in range(args.random_cases):
        left, right = rng.randint(1, 4), rng.randint(1, 4)
        pairs = list(itertools.product(range(left), range(right)))
        pairs = rng.sample(pairs, rng.randint(1, min(7, len(pairs))))
        cases.append((left, right, [(s, t, rng.randint(1, 4)) for s, t in pairs]))
    counters = dict(cases=0, dyad_labels=0, odd_total_cases=0, nonlocal_forced=0,
                    minority_above_one=0)
    for left, right, edges in cases:
        minority = enumerate_minority(left, right, edges)
        truth = [int(v > 0) for v in minority]
        inp = [f"{left} {right} {len(edges)}"] + [f"{s} {t} {w}" for s, t, w in edges]
        for options, expected in [([], truth), (["--minority"], minority)]:
            result = subprocess.run([str(args.binary.resolve()), *options],
                                    input="\n".join(inp)+"\n", text=True,
                                    capture_output=True, check=True)
            actual = list(map(int, result.stdout.splitlines()))
            assert actual == expected, (left, right, edges, expected, actual)
        counters["cases"] += 1
        counters["dyad_labels"] += len(edges)
        counters["odd_total_cases"] += sum(w for _, _, w in edges) % 2
        counters["minority_above_one"] += sum(v > 1 for v in minority)
        for (s, t, w), forced in zip(edges, truth):
            ds = sum(v for a, _, v in edges if a == s)
            dt = sum(v for _, b, v in edges if b == t)
            if forced and w <= (min(ds, dt) + 1) // 2:
                counters["nonlocal_forced"] += 1
    print(json.dumps(counters, sort_keys=True))


if __name__ == "__main__":
    main()
