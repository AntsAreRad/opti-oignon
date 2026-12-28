"""Write tests/made/pictures.txt: small pictures of every kind, and what Pillow makes of them.

One a line: its name, the file in hexadecimal, its size, its points on white; then the same brought to other sizes.
Run by hand, with Pillow: python3 tools/pictures.py > tests/made/pictures.txt
"""
import io

from PIL import Image, ImageOps


def points(wide, high, bands):
    return bytes((x * 37 + y * 11 + band * 71 + x * y * 5) % 256 for y in range(high) for x in range(wide) for band in range(bands))


def told(name, data, seen=None):
    seen = seen or ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    clear = seen.convert("RGBA")
    white = Image.new("RGBA", clear.size, (255, 255, 255, 255))
    white.alpha_composite(clear)
    seen = white.convert("RGB")
    print(name, data.hex(), *seen.size, seen.tobytes().hex())


def saved(image, kind, **how):
    out = io.BytesIO()
    image.save(out, kind, **how)
    return out.getvalue()


colours = Image.frombytes("RGB", (7, 5), points(7, 5, 3))
clear = Image.frombytes("RGBA", (6, 4), points(6, 4, 4))
told("png", saved(colours, "PNG"))
told("png-clear", saved(clear, "PNG"))
told("png-grey", saved(colours.convert("L"), "PNG"))
told("png-few", saved(colours.quantize(8), "PNG"))
told("bmp", saved(colours, "BMP"))
told("gif", saved(colours.quantize(16), "GIF"))
told("webp", saved(colours, "WEBP", lossless=True))
told("webp-clear", saved(clear, "WEBP", lossless=True, exact=True))
smooth = Image.new("RGB", (24, 16))
smooth.putdata([(x * 10, y * 15, 90) for y in range(16) for x in range(24)])
told("jpeg", saved(smooth, "JPEG", quality=95, subsampling=0))
turn = Image.Exif()
turn[0x0112] = 6
told("jpeg-turned", saved(smooth, "JPEG", quality=95, subsampling=0, exif=turn))
large = Image.frombytes("RGB", (23, 17), points(23, 17, 3))
data = saved(large, "PNG")
for size in [(10, 40), (46, 5), (23, 9), (1, 1), (64, 64)]:
    told(f"sized-{size[0]}x{size[1]}", data, large.resize(size, Image.BICUBIC))
