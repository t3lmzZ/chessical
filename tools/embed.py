"""embed: puts a trained network of strong mode (.cbn, see train.cpp) into chessical.cpp as text.

    python embed.py <network.cbn> [chessical.cpp]

The format is that of the small network (see Ev::readNetwork): 6 bits per character, every row of numbers starts with 4 bits, k;
a number z is written as z >> k ones, a zero and the lowest k bits of z, or as 20 ones and 24 bits. The lowest bit of z is the
sign. The rows of the king areas after the first one hold the difference to the first: they are similar, so that is shorter. The
same goes for the output weights of the first group: they hold the difference to the rows without passed pawns (0 to 7).
"""
import array, os, re, struct, sys

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"


def write_row(numbers):
    z = [(v << 1) if v >= 0 else ((-v - 1) << 1 | 1) for v in numbers]
    cost = lambda k: sum((x >> k) + 1 + k if (x >> k) < 20 else 44 for x in z)
    k = min(range(16), key=cost)
    parts = [format(k, "04b")]
    for x in z:
        ones = x >> k
        if ones < 20:
            parts.append("1" * ones + "0" + (format(x & ((1 << k) - 1), "0%db" % k) if k else ""))
        else:
            parts.append("1" * 20 + format(x, "024b"))
    return "".join(parts)


def main():
    path = sys.argv[1]
    source = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chessical.cpp")
    data = open(path, "rb").read()
    magic, hidden, areas, sets, multiplier, shift, _, _ = struct.unpack_from("<8i", data, 0)
    if magic not in (0x314E4243, 0x324E4243):
        sys.exit(path + " is not a network of strong mode")
    king = list(data[32:96])
    at = 96

    def numbers(count):
        nonlocal at
        a = array.array("h")
        a.frombytes(data[at:at + 2 * count])
        if sys.byteorder == "big":
            a.byteswap()
        at += 2 * count
        return a

    bits = [write_row([hidden, areas, sets, multiplier, shift]), write_row(king)]
    rows = [numbers(hidden) for _ in range(areas * 768)]
    for i, row in enumerate(rows):
        bits.append(write_row(row if i < 768 else [x - y for x, y in zip(row, rows[i % 768])]))
    bits.append(write_row(numbers(hidden)))
    output = [[v * (8 if magic == 0x314E4243 else 1) for v in numbers(hidden)] for _ in range(sets * 2)]
    for i, row in enumerate(output):
        bits.append(write_row([x - y for x, y in zip(row, output[i & 15])] if 16 <= i < 256 else row))
    biases = struct.unpack_from("<%di" % sets, data, at)
    at += 4 * sets
    if at != len(data):
        sys.exit("the file has another size than its header says")
    # (the output biases need more than 24 bits: written in two halves)
    bits.append(write_row([h for b in biases for h in (b >> 16, (b & 0xFFFF) - 32768)]))
    text = "".join(bits)
    text += "0" * (-len(text) % 6)
    chars = "".join(ALPHABET[int(text[i:i + 6], 2)] for i in range(0, len(text), 6))
    lines = "\n".join('"%s"' % chars[i:i + 150] for i in range(0, len(chars), 150))

    code = open(source, encoding="utf-8", newline="").read()
    end = "\r\n" if "\r\n" in code else "\n"
    pattern = re.compile(r'extern const char CHESSICAL_STRONG_NETWORK\[\] =\s*(?:"[^"]*"\s*)+;')
    if len(pattern.findall(code)) != 1:
        sys.exit("no single place for the network in " + source)
    code = pattern.sub(lambda m: "extern const char CHESSICAL_STRONG_NETWORK[] =" + end + lines.replace("\n", end) + ";", code)
    open(source, "w", encoding="utf-8", newline="").write(code)
    print("%d neurons, %d areas, %d sets: %.2f million characters" % (hidden, areas, sets, len(chars) / 1e6))


main()
