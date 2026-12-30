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


def case(point: int) -> int:
    """1 for a small letter, 2 for a capital or what begins as one, 0 for any other character."""
    return {"Ll": 1, "Lu": 2, "Lt": 2}.get(unicodedata.category(chr(point)), 0)


def runs(of) -> list[str]:
    starts, before = [], None
    for point in range(0x110000):
        now = of(point)
        if now != before:
            starts.append(f"{point << 3 | now:#x}")
            before = now
    return starts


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
    starts, cases = runs(kind), runs(case)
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
    print("/// Where each run of letters of one case starts, times eight, plus its case: small, capital, neither.")
    print(f"pub const CASES: [u32; {len(cases)}] = [\n{rows(cases)}\n];\n")
    print("/// The first character of what each one decomposes to.")
    print(f"pub const FIRST: [(u32, u32); {len(first)}] = [\n{rows(first)}\n];")


main()
