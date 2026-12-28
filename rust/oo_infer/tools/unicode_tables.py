"""Write src/unicode_tables.rs from this Python's Unicode data: python3 -I tools/unicode_tables.py > src/unicode_tables.rs

The version is the one the tokenizers in use were made with: a newer one would cut the same text elsewhere.
"""
import sys
import unicodedata

WANTED = "15.1.0"
KINDS = {"L": 1, "Mn": 2, "N": 3, "P": 4, "C": 5, "S": 6, "Z": 6, "Mc": 7, "Me": 7}


def kind(point: int) -> int:
    category = unicodedata.category(chr(point))
    return 0 if category == "Cn" else KINDS.get(category) or KINDS[category[0]]


def rows(values: list[str]) -> str:
    lines, line = [], "   "
    for value in values:
        if len(line) + len(value) > 118:
            lines.append(line)
            line = "   "
        line += f" {value},"
    return "\n".join([*lines, line])


def main() -> None:
    if unicodedata.unidata_version != WANTED:
        sys.exit(f"Unicode {unicodedata.unidata_version}, not {WANTED}")
    starts, before = [], None
    for point in range(0x110000):
        now = kind(point)
        if now != before:
            starts.append(f"{point << 3 | now:#x}")
            before = now
    first = []
    for point in range(0x110000):
        # The syllables of Hangul are computed.
        if 0xD800 <= point <= 0xDFFF or 0xAC00 <= point < 0xAC00 + 11172:
            continue
        alone = ord(unicodedata.normalize("NFD", chr(point))[0])
        if alone != point:
            first.append(f"({point:#x}, {alone:#x})")
    print(f"//! Unicode {WANTED}, written by tools/unicode_tables.py.\n")
    print("/// Where each run of characters of one kind starts, times eight, plus its kind.")
    print(f"pub const KINDS: [u32; {len(starts)}] = [\n{rows(starts)}\n];\n")
    print("/// The first character of what each one decomposes to.")
    print(f"pub const FIRST: [(u32, u32); {len(first)}] = [\n{rows(first)}\n];")


main()
