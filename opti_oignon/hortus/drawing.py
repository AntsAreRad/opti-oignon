"""The garden's four views as pictures: what the engine draws, written as a PNG the page can show.

The engine gives a colour number a pixel and the table of its colours; the first number is the air, seen through. A
picture is made with the standard library alone, and of each one is kept for the day and one for the night.
"""

import base64
import struct
import threading
import zlib

checkpoint_before_apply = True

_held = {}
_lock = threading.Lock()


def png(pixels, wide, palette):
    """A PNG of one byte a pixel, each a place in ``palette``; the first colour is transparent."""
    high = len(pixels) // wide
    if wide * high != len(pixels) or not 0 < len(palette) <= 256:
        raise ValueError("a picture is whole lines of known colours")

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    lines = b"".join(b"\x00" + pixels[at:at + wide] for at in range(0, len(pixels), wide))
    colours = b"".join(colour.to_bytes(3, "big") for colour in palette)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", colours) + chunk(b"tRNS", b"\x00") + chunk(b"IDAT", zlib.compress(lines, 6)) + chunk(b"IEND", b""))


def runs(letters):
    """``ttt..`` as ``3t2.``: how many, and of what."""
    out, at = [], 0
    while at < len(letters):
        end = at
        while end < len(letters) and letters[end] == letters[at]:
            end += 1
        out.append(f"{end - at}{letters[at]}")
        at = end
    return "".join(out)


def of(told, key):
    """The page's picture from the engine's answer ``told``, a function; asked once for each ``key``: a day, a quarter of an
    hour, then which picture and whether by night, of which the last is kept."""
    kept = key[2:]
    with _lock:
        held = _held.get(kept)
        if held is None or held[0] != key:
            drawn = told()
            image = png(bytes.fromhex(drawn["pixels"]), drawn["wide"], drawn["palette"])
            held = _held[kept] = (key, drawn | {
                "image": "data:image/png;base64," + base64.b64encode(image).decode("ascii"),
                "things": {name: box for name, *box in drawn["things"]},
            })
            for spent in ("pixels", "palette", "wide"):
                del held[1][spent]
            if "open" in drawn:
                held[1]["open"] = runs(drawn["open"])
        return held[1]


def reset():
    """Forget the pictures held."""
    with _lock:
        _held.clear()
