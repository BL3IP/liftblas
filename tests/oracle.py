#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Checks DGEMM on the GPU against exact fractions: oracle.py build/plain/steps [SEED]

The library chooses scales and planes for difficult inputs. Then every entry must keep the promise of the rule, before and after the last
rounding, and must be bit for bit that of the model in reference.py for the same plan."""
import hashlib
import random
import struct
import subprocess
import sys

import inputs
import reference as R


class Library:
    def __init__(self, program):
        self.run = subprocess.Popen([program, 'serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self, kind, count):
        data = self.run.stdout.read(struct.calcsize(kind) * count)
        return struct.unpack(f'<{count}{kind}', data)

    def product(self, a, b, most=28):
        m, n, k = len(a), len(b), len(a[0])
        numbers = [x for line in a + b for x in line]
        self.run.stdin.write(struct.pack('<4I', m, n, k, most) + struct.pack(f'<{len(numbers)}d', *numbers))
        self.run.stdin.flush()
        planes, scales, t = self.read('I', 1)[0], self.read('i', m + n), self.read('d', m * n)
        return planes, list(scales[:m]), list(scales[m:]), [[t[i + j * m] for j in range(n)] for i in range(m)]


def problems(a, b, answer):
    planes, p, q, t = answer
    plan = (planes, p, q)
    _, model = R.product(a, b, plan=plan)
    for i, row in enumerate(a):
        for j, column in enumerate(b):
            if struct.pack('<d', t[i][j]) != struct.pack('<d', model[i][j]):
                yield f'({i}, {j}) is {t[i][j].hex()}, the model says {model[i][j].hex()}'
            if not R.check(row, column, t[i][j])[0]:
                yield f'({i}, {j}) is too far from the truth'
            if not inputs.theorem1(row, column, (planes, [p[i]], [q[j]])):
                yield f'({i}, {j}): the integer breaks the promise'


def main():
    library, seed = Library(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    count = refused = more = wrong = 0
    asked, answered = hashlib.sha256(), hashlib.sha256()
    for name, a, b in inputs.everything(random.Random(seed)):
        answer = library.product(a, b)
        asked.update(b''.join(struct.pack('<d', x) for line in a + b for x in line))
        answered.update(struct.pack('<I', answer[0]) + b''.join(struct.pack('<iid', p, q, t) for p, line in zip(answer[1], answer[3]) for q, t in zip(answer[2], line)))
        want = R.select([R.scan(r) for r in a], [R.scan(c) for c in b], len(a[0]), 1)
        count += 1
        if answer[0] == 0:
            refused += 1
            if not isinstance(want, str):
                wrong += 1
                print(f'WRONG   {name}, k {len(a[0])}: refused, {want[0]} planes are enough')
            continue
        bad = list(problems(a, b, answer))
        if isinstance(want, str):
            bad.append(f'accepted, although: {want}')
        if not isinstance(want, str):
            more += answer[0] > max(want[0], R.S_MIN)
            if answer[0] > max(want[0], R.S_MIN) + 1:
                bad.append(f'{answer[0]} planes, {want[0]} are enough')
        if bad:
            wrong += 1
            print(f'WRONG   {name}, k {len(a[0])}: ' + '; '.join(bad[:3]))
    print(f'{count} difficult inputs, {refused} refused as they must be, {more} with one plane more than the model, {wrong} wrong')
    print(f'the same questions {asked.hexdigest()[:16]} must have the same answers {answered.hexdigest()[:16]} on every GPU')
    return wrong != 0


if __name__ == '__main__':
    sys.exit(main())
