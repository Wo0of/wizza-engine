"""Extract text from user-selected documents in a disposable offline worker."""
import io
from pathlib import Path
import re
import subprocess
import sys
import threading
import zipfile

MAX_BYTES = 12 * 1024**2
MAX_CHARS = 150000
slots = threading.BoundedSemaphore(2)


def handle_document(handler):
    def error(status, message):
        handler._send_json(status, {"error": {"message": message}})
    kind = handler.headers.get("X-Wizza-Attachment", "")
    length = handler.headers.get("Content-Length", "")
    if (kind not in {"pdf", "docx", "pptx", "xlsx"} or handler.headers.get("Transfer-Encoding")
            or not re.fullmatch(r"[0-9]{1,9}", length) or not 0 < int(length) <= MAX_BYTES):
        handler.close_connection = True
        return error(400, "Choose a PDF, DOCX, PPTX or XLSX up to 12 MiB.")
    if not slots.acquire(blocking=False):
        handler.close_connection = True
        return error(429, "Document reader busy. Try again in a moment.")
    try:
        payload = handler.rfile.read(int(length))
        proc = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), kind],
                              input=payload, capture_output=True, timeout=20,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        text = proc.stdout.decode("utf8", "replace")
        if proc.returncode:
            return error(422, text[:180] or "Cannot read this document. Check the format or password.")
        handler._send_json(200, {"text": text})
    except subprocess.TimeoutExpired:
        error(422, "Document took too long to read. Try fewer pages.")
    finally:
        slots.release()


def pages(data):
    import pypdfium2 as pdf
    doc = pdf.PdfDocument(data)
    if len(doc) > 250:
        raise ValueError("PDF exceeds 250 pages. Split it first.")
    for number, page in enumerate(doc, 1):
        text = page.get_textpage().get_text_bounded().strip()
        if text:
            yield f"[Page {number}]\n{text}"
        page.close()


def office(data, kind):
    from defusedxml.ElementTree import fromstring
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.filelist) > 3000 or sum(i.file_size for i in z.filelist) > 32 * 1024**2:
            raise ValueError("Office document exceeds the extraction limit.")
        def xml(name):
            return fromstring(z.read(name))
        def nodes(pattern):
            return sorted((n for n in z.namelist() if re.fullmatch(pattern, n)),
                          key=lambda n: int(re.search(r"\d+", n)[0]))
        def rich(element):
            return "".join(t.text or "" for t in element.iterfind(".//{*}t"))
        if kind in ("docx", "pptx"):
            files = ["word/document.xml"] if kind == "docx" else nodes(r"ppt/slides/slide\d+\.xml")
            for i, name in enumerate(files, 1):
                if kind == "pptx":
                    yield f"[Slide {i}]"
                for para in xml(name).iterfind(".//{*}p"):
                    yield rich(para)
        else:
            strings = ([rich(si) for si in xml("xl/sharedStrings.xml")]
                       if "xl/sharedStrings.xml" in z.namelist() else [])
            for i, name in enumerate(nodes(r"xl/worksheets/sheet\d+\.xml"), 1):
                yield f"[Sheet {i}]"
                for row in xml(name).iterfind(".//{*}row"):
                    cells = []
                    for cell in row.iterfind("{*}c"):
                        value = cell.findtext("{*}v") or ""
                        if cell.get("t") == "s":
                            value = strings[int(value)]
                        elif cell.get("t") == "inlineStr":
                            value = rich(cell)
                        if value:
                            cells.append(cell.get("r", "") + "=" + value)
                    yield "\t".join(cells)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache" / "studio-docs"))
    kind = sys.argv[1]
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    lines = pages(data) if kind == "pdf" else office(data, kind)
    result, total = [], 0
    for line in lines:
        if line.strip():
            total += len(line) + 1
            if total > MAX_CHARS:
                raise ValueError("Over 150,000 characters. Split the document first.")
            result.append(line)
    if not result:
        raise ValueError("No readable text. For scans, attach a page as an image.")
    sys.stdout.buffer.write("\n".join(result).encode())


if __name__ == "__main__":
    try:
        main()
    except ImportError:
        sys.exit("Missing readers. Extract the complete Wizza Windows package and run WIZZA.cmd.")
    except ValueError as exc:
        sys.stdout.buffer.write(str(exc)[:180].encode())
        sys.exit(1)
