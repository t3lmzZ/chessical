#!/usr/bin/env python3
"""Puts together what several machines have tuned (files of `arena spsa`).

  python3 farm.py merge <base> <out> <file> [<file> ...]
      every file started from <base>: the changes of all of them are added up, and so are their iterations. That is what one
      machine would have done with all their games, if it isn't left too long
  python3 farm.py mean <out> <file> [<file> ...]
      the average of several states of one run: less noise than the last state alone"""
import sys


def read(path):
    numbers, iteration = {}, 0
    for line in open(path, encoding='utf-8'):
        p = line.split()
        if len(p) == 2 and p[0] == 'iter':
            iteration = int(p[1])
        elif len(p) == 5 and p[0].startswith('s_'):
            numbers[p[0]] = [float(x) for x in p[1:]]
    return iteration, numbers


def write(path, iteration, numbers):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('iter %d\n' % iteration)
        for name, (value, low, high, step) in numbers.items():
            f.write('%s %.4f %g %g %g\n' % (name, value, low, high, step))


if len(sys.argv) >= 5 and sys.argv[1] == 'merge':
    k0, base = read(sys.argv[2])
    files = [read(p) for p in sys.argv[4:]]
    out = {}
    for _, numbers in files:                      # (a number one of them doesn't have, or that is new, keeps the value it has)
        for name, row in numbers.items():
            out.setdefault(name, list(base.get(name, row)))
    for name, row in out.items():
        for _, numbers in files:
            if name in numbers and name in base:
                row[0] += numbers[name][0] - base[name][0]
        row[0] = min(max(row[0], row[1]), row[2])
    write(sys.argv[3], k0 + sum(k - k0 for k, _ in files), out)
elif len(sys.argv) >= 4 and sys.argv[1] == 'mean':
    files = [read(p) for p in sys.argv[3:]]
    out = {name: list(row) for name, row in files[-1][1].items()}
    for name, row in out.items():
        values = [numbers[name][0] for _, numbers in files if name in numbers]
        row[0] = sum(values) / len(values)
    write(sys.argv[2], files[-1][0], out)
else:
    sys.exit(__doc__)
