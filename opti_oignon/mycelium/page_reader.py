"""The program that reads a document's bytes, run apart from the application (``pages.py`` starts it): the bytes on its
standard input, the text on its standard output, UTF-8, a form feed after each page. ``pdf``: by pypdf, where the
system has no ``pdftotext``; ``docx``: by the standard library, its headings written as Markdown's, a table's row on
one line. It imports nothing of the package: a file made to break its reader breaks this process alone. Exit codes: 0
read, 3 no reader installed, 4 not a document it reads."""
import io
import re
import sys

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_XML = 200_000_000


def pdf(data):
    from pypdf import PdfReader

    for page in PdfReader(io.BytesIO(data)).pages:
        yield page.extract_text() or ""


def docx(data):
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(io.BytesIO(data)) as held:
        def tree(name):
            if held.getinfo(name).file_size > MAX_XML:
                raise ValueError("too large")
            # A "Strict" file's names are the same under another address.
            return ET.fromstring(held.read(name).replace(b"http://purl.oclc.org/ooxml/wordprocessingml/main",
                                                         W[1:-1].encode()))

        # A style's name is English whatever Word's language: "heading 2", "Title".
        levels = {}
        if "word/styles.xml" in held.namelist():
            for style in tree("word/styles.xml").iter(W + "style"):
                name = style.find(W + "name")
                said = (name.get(W + "val") or "").lower() if name is not None else ""
                found = re.fullmatch(r"heading ([1-6])", said)
                if found or said == "title":
                    levels[style.get(W + "styleId")] = int(found.group(1)) if found else 1
        body = tree("word/document.xml").find(W + "body")

    def words(node):
        out = []
        for item in node.iter():
            if item.tag == W + "t":
                out.append(item.text or "")
            elif item.tag in (W + "tab", W + "br", W + "cr", W + "p"):
                out.append(" ")         # a paragraph of a cell is apart from the one before it
        return " ".join("".join(out).split())

    def blocks(node):
        for block in node:
            if block.tag in (W + "sdt", W + "sdtContent", W + "customXml", W + "ins"):
                yield from blocks(block)        # what a form or a revision wraps
            else:
                yield block

    lines = []
    for block in [] if body is None else blocks(body):
        if block.tag == W + "tbl":
            lines += [" | ".join(words(cell) for cell in row.iter(W + "tc")) for row in block.iter(W + "tr")] + [""]
        elif block.tag == W + "p":
            said = words(block)
            style = block.find(f"{W}pPr/{W}pStyle")
            level = levels.get(style.get(W + "val")) if style is not None else None
            if said:
                lines += [("#" * level + " " if level else "") + said, ""]
    yield "\n".join(lines)


def main(argv):
    try:
        for page in {"pdf": pdf, "docx": docx}[argv[1]](sys.stdin.buffer.read()):
            sys.stdout.buffer.write(page.replace("\f", "\n").encode("utf-8", "replace") + b"\f")
    except ImportError:
        return 3
    except Exception:  # noqa: BLE001 - whatever a file breaks: said by the code alone, never by its words
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
