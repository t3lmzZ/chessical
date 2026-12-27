#!/usr/bin/env python3
"""Writes tuned numbers into chessical.cpp:  python3 tools/numbers.py <file of arena spsa> chessical.cpp

The file has lines "s_<Name> <value> ...". Every value becomes the default of that number in CHESSICAL_STRONG_TUNABLES,
rounded the way the test matches round them."""
import math, re, sys

numbers, target = sys.argv[1], sys.argv[2]
source = open(target, encoding='utf-8').read()
begin = source.index('#define CHESSICAL_STRONG_TUNABLES(X)')
end = source.index('#define X(name, value)', begin)
block = source[begin:end]
changed = 0
for line in open(numbers, encoding='utf-8'):
    part = line.split()
    if len(part) < 2 or not part[0].startswith('s_'):
        continue
    name, value = part[0][2:], float(part[1])
    value = math.floor(value + 0.5) if value >= 0 else -math.floor(-value + 0.5)
    block, n = re.subn(r'X\(%s, -?\d+\)' % re.escape(name), 'X(%s, %d)' % (name, value), block)
    if n != 1:
        sys.exit('%s: found %d times' % (name, n))
    changed += 1
open(target, 'w', encoding='utf-8').write(source[:begin] + block + source[end:])
print(changed, 'numbers written')
