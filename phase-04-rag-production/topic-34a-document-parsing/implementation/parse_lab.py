"""Topic 34a - Document parsing lab.

A stdlib-only, deterministic lab that answers one question:

    What survives the trip from a document to a retrieval chunk?

The lab builds a small but real PDF (native text, two pages, headings, a
two-column section, repeated headers/footers, and two tables), parses it two
ways, and measures the difference:

    naive extraction      -> text in content-stream order, no structure
    structure-aware parse -> headings, tables, lists, reading order, boilerplate

It also parses the same handbook rendered as Markdown and HTML, so the
structure model can be compared across formats.

Everything here is deliberately small and offline.  The PDF reader handles the
subset of PDF that the writer emits; it is a teaching parser, not a replacement
for PyMuPDF.  The limitations are listed in notes.md and in ``LOSSES``.

Run:

    python parse_lab.py

ASCII-only output so Windows consoles do not mangle it.
"""

from __future__ import annotations

import html
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextRun:
    """One text-showing operator, with the coordinates it was drawn at."""

    page: int
    x: float
    y: float
    text: str
    font: str
    size: float
    seq: int


@dataclass
class Row:
    """Text runs that share a baseline (within tolerance)."""

    page: int
    y: float
    runs: list[TextRun]

    @property
    def text(self) -> str:
        return " ".join(r.text for r in self.runs)

    @property
    def size(self) -> float:
        return max((r.size for r in self.runs), default=10.0)

    @property
    def bold(self) -> bool:
        return any("Bold" in r.font for r in self.runs)

    @property
    def x0(self) -> float:
        return min((r.x for r in self.runs), default=0.0)

    @property
    def x1(self) -> float:
        return max((r.x + _approx_width(r) for r in self.runs), default=0.0)

    def fragments(self, max_gap: float = 30.0) -> list["Fragment"]:
        """Split a row at large horizontal gaps (columns, table cells)."""
        if not self.runs:
            return []
        groups: list[list[TextRun]] = [[self.runs[0]]]
        for prev, run in zip(self.runs, self.runs[1:]):
            gap = run.x - (prev.x + _approx_width(prev))
            if gap > max_gap:
                groups.append([run])
            else:
                groups[-1].append(run)
        return [_make_fragment(group) for group in groups]


@dataclass
class Fragment:
    """A horizontal piece of a row that belongs to one visual column."""

    page: int
    y: float
    x0: float
    x1: float
    text: str
    size: float
    bold: bool
    seq: int


@dataclass
class Block:
    """A structure-aware unit: heading, paragraph, list, or table."""

    kind: str
    text: str = ""
    level: int = 0
    items: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    page: int = 0
    y: float = 0.0
    x: float = 0.0
    order: int = 0


@dataclass
class ParsedDoc:
    blocks: list[Block]
    pages: int
    info: dict[str, str]
    runs: list[TextRun]
    source_format: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class PdfProfile:
    pages: int
    text_chars: int
    image_pages: int
    decision: str
    reasons: list[str]


class PdfParseError(RuntimeError):
    pass


def _approx_width(run: TextRun) -> float:
    """Rough Helvetica advance: half an em per character."""
    return len(run.text) * run.size * 0.5


def _make_fragment(runs: Sequence[TextRun]) -> Fragment:
    text = " ".join(r.text for r in runs)
    x0 = min(r.x for r in runs)
    x1 = max(r.x + _approx_width(r) for r in runs)
    return Fragment(
        page=runs[0].page,
        y=runs[0].y,
        x0=x0,
        x1=x1,
        text=text,
        size=max(r.size for r in runs),
        bold=any("Bold" in r.font for r in runs),
        seq=min(r.seq for r in runs),
    )


# ---------------------------------------------------------------------------
# PDF writer
# ---------------------------------------------------------------------------


@dataclass
class PdfPage:
    width: float = 612.0
    height: float = 792.0
    ops: list[str] = field(default_factory=list)
    has_image: bool = False

    def text(
        self,
        x: float,
        y: float,
        text: str,
        font: str = "F1",
        size: float = 10.0,
    ) -> None:
        self.ops.append(
            f"BT /{font} {size:g} Tf 1 0 0 1 {x:g} {y:g} Tm "
            f"({_pdf_escape(text)}) Tj ET"
        )


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _serialize_pdf(objs: dict[int, bytes], root: int = 1, info_ref: int | None = None) -> bytes:
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n".encode("ascii")
        out += objs[num]
        out += b"\nendobj\n"
    xref_pos = len(out)
    max_num = max(objs)
    out += f"xref\n0 {max_num + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for num in range(1, max_num + 1):
        if num in offsets:
            out += f"{offsets[num]:010d} 00000 n \n".encode("ascii")
        else:
            out += b"0000000000 65535 f \n"
    trailer = f"trailer\n<< /Size {max_num + 1} /Root {root} 0 R"
    if info_ref is not None:
        trailer += f" /Info {info_ref} 0 R"
    trailer += f" >>\nstartxref\n{xref_pos}\n%%EOF\n"
    out += trailer.encode("ascii")
    return bytes(out)


def build_pdf(pages: Sequence[PdfPage], info: dict[str, str] | None = None) -> bytes:
    """Write a small, valid PDF with Helvetica text and optional gray images."""
    info = info or {}
    objs: dict[int, bytes] = {}
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[3] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )
    objs[4] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
        b"/Encoding /WinAnsiEncoding >>"
    )
    objs[5] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique "
        b"/Encoding /WinAnsiEncoding >>"
    )

    num = 7
    kids: list[str] = []
    page_specs: list[tuple[int, int, PdfPage]] = []
    for page in pages:
        page_num, content_num = num, num + 1
        num += 2
        kids.append(f"{page_num} 0 R")
        page_specs.append((page_num, content_num, page))

    image_num = None
    if any(p.has_image for p in pages):
        image_num = num
        num += 1

    for page_num, content_num, page in page_specs:
        ops = list(page.ops)
        if page.has_image:
            ops.append(f"q {page.width:g} 0 0 {page.height:g} 0 0 cm /Im1 Do Q")
        content = ("\n".join(ops)).encode("latin-1")
        compressed = zlib.compress(content)
        objs[content_num] = (
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(compressed)
            + compressed
            + b"\nendstream"
        )
        resources = "/Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >>"
        if page.has_image:
            resources += f" /XObject << /Im1 {image_num} 0 R >>"
        objs[page_num] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page.width:g} {page.height:g}] "
            f"/Resources << {resources} >> /Contents {content_num} 0 R >>"
        ).encode("latin-1")

    objs[2] = (
        f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    ).encode("ascii")

    if image_num is not None:
        pixels = bytes((x * 32 + y * 8) % 256 for y in range(8) for x in range(8))
        objs[image_num] = (
            b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8 "
            b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length 64 >>\nstream\n"
            + pixels
            + b"\nendstream"
        )

    info_parts = " ".join(
        f"/{key} ({_pdf_escape(str(value))})" for key, value in info.items()
    )
    objs[6] = f"<< {info_parts} >>".encode("latin-1")
    return _serialize_pdf(objs, root=1, info_ref=6)


def wrap_text(text: str, width_pt: float, size: float) -> list[str]:
    """Greedy wrap using the same half-em estimate as the writer."""
    max_chars = max(10, int(width_pt / (size * 0.5)))
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_table(
    page: PdfPage,
    top_y: float,
    x_positions: Sequence[float],
    rows: Sequence[Sequence[str]],
    size: float = 9.0,
    row_gap: float = 14.0,
) -> None:
    """Draw a table column-by-column.

    This is the important adversarial detail: real PDF generators often emit
    table text in column order, not row order.  A naive extractor then reads
    all first-column cells, then all second-column cells, and the row relation
    is lost even though every character is present.
    """
    for col, x in enumerate(x_positions):
        for row_index, row in enumerate(rows):
            font = "F2" if row_index == 0 else "F1"
            page.text(x, top_y - row_index * row_gap, row[col], font, size)


# ---------------------------------------------------------------------------
# PDF reader: objects, streams, content tokens, text runs
# ---------------------------------------------------------------------------


@dataclass
class PdfObject:
    num: int
    dict_text: str
    stream: bytes | None


_OBJ_HEADER = re.compile(rb"(?m)^(\d+)\s+(\d+)\s+obj\b")
_STREAM_RE = re.compile(rb"(?s)\bstream\r?\n(.*?)\r?\nendstream")


def _pdf_unescape(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            simple = {
                "n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f",
                "(": "(", ")": ")", "\\": "\\",
            }
            if nxt in simple:
                out.append(simple[nxt])
                i += 2
            elif nxt.isdigit():
                digits = text[i + 1:i + 4]
                j = 0
                while j < len(digits) and digits[j].isdigit() and j < 3:
                    j += 1
                out.append(chr(int(digits[:j], 8) & 0xFF))
                i += 1 + j
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pdf_objects(data: bytes) -> dict[int, PdfObject]:
    """Find ``N 0 obj ... endobj`` bodies and inflate FlateDecode streams."""
    objs: dict[int, PdfObject] = {}
    headers = list(_OBJ_HEADER.finditer(data))
    for index, header in enumerate(headers):
        num = int(header.group(1))
        start = header.end()
        end = data.find(b"endobj", start)
        if end < 0:
            end = headers[index + 1].start() if index + 1 < len(headers) else len(data)
        body = data[start:end]
        stream = None
        dict_text = body.decode("latin-1", "replace")
        match = _STREAM_RE.search(body)
        if match:
            stream = match.group(1)
            dict_text = body[:match.start()].decode("latin-1", "replace")
            if "/FlateDecode" in dict_text:
                try:
                    stream = zlib.decompress(stream)
                except zlib.error:
                    stream = None
        objs[num] = PdfObject(num, dict_text, stream)
    return objs


def _extract_info(objs: dict[int, PdfObject]) -> dict[str, str]:
    for obj in objs.values():
        if "/Title" in obj.dict_text and "/Type" not in obj.dict_text:
            info: dict[str, str] = {}
            for key in ("Title", "Author", "Creator", "CreationDate"):
                match = re.search(
                    rf"/{key}\s*\(((?:[^()\\]|\\.)*)\)", obj.dict_text, re.S
                )
                if match:
                    info[key] = _pdf_unescape(match.group(1))
            return info
    return {}


def _read_literal_string(data: bytes, i: int) -> tuple[str, int]:
    """Read a PDF literal string starting at ``data[i] == '('``."""
    depth = 1
    i += 1
    out = bytearray()
    while i < len(data) and depth > 0:
        ch = data[i]
        if ch == 0x5C:  # backslash
            i += 1
            if i >= len(data):
                break
            esc = data[i]
            simple = {
                ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8,
                ord("f"): 12, ord("("): 40, ord(")"): 41, ord("\\"): 92,
            }
            if esc in simple:
                out.append(simple[esc])
                i += 1
            elif 48 <= esc <= 55:
                octal = 0
                count = 0
                while i < len(data) and count < 3 and 48 <= data[i] <= 55:
                    octal = octal * 8 + (data[i] - 48)
                    i += 1
                    count += 1
                out.append(octal & 0xFF)
            elif esc in (10, 13):
                if esc == 13 and i + 1 < len(data) and data[i + 1] == 10:
                    i += 1
                i += 1
            else:
                out.append(esc)
                i += 1
        elif ch == 0x28:  # (
            depth += 1
            out.append(ch)
            i += 1
        elif ch == 0x29:  # )
            depth -= 1
            if depth > 0:
                out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return out.decode("latin-1"), i


def _parse_token(data: bytes, i: int) -> tuple[tuple[str, object] | None, int]:
    n = len(data)
    while i < n and data[i] in b" \t\r\n\f\0":
        i += 1
    if i >= n:
        return None, i
    ch = data[i]
    if ch == 0x25:  # %
        while i < n and data[i] not in b"\r\n":
            i += 1
        return _parse_token(data, i)
    if ch == 0x28:  # (
        string, i = _read_literal_string(data, i)
        return ("string", string), i
    if ch == 0x3C:  # <
        if i + 1 < n and data[i + 1] == 0x3C:
            depth = 0
            j = i
            while j < n:
                if data[j:j + 2] == b"<<":
                    depth += 1
                    j += 2
                elif data[j:j + 2] == b">>":
                    depth -= 1
                    j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            return ("dict", data[i:j]), j
        j = i + 1
        hex_digits: list[str] = []
        while j < n and data[j] != 0x3E:
            if data[j] not in b" \t\r\n\f":
                hex_digits.append(chr(data[j]))
            j += 1
        digits = "".join(hex_digits)
        if len(digits) % 2:
            digits += "0"
        try:
            string = bytes.fromhex(digits).decode("latin-1")
        except ValueError:
            string = ""
        return ("string", string), j + 1
    if ch == 0x5B:  # [
        items: list[tuple[str, object]] = []
        i += 1
        while i < n:
            while i < n and data[i] in b" \t\r\n\f\0":
                i += 1
            if i >= n:
                break
            if data[i] == 0x5D:  # ]
                i += 1
                break
            token, i = _parse_token(data, i)
            if token is None:
                break
            items.append(token)
        return ("array", items), i
    if ch == 0x2F:  # /
        j = i + 1
        while j < n and data[j] not in b" \t\r\n\f\0()<>[]{}/%":
            j += 1
        return ("name", data[i + 1:j].decode("latin-1")), j
    if ch in b"+-.0123456789":
        match = re.match(rb"[+-]?(?:\d+\.?\d*|\.\d+)", data[i:])
        if match:
            return ("number", match.group(0).decode("ascii")), i + match.end()
    j = i
    while j < n and data[j] not in b" \t\r\n\f\0()<>[]{}/%":
        j += 1
    if j == i:
        j += 1
    return ("op", data[i:j].decode("latin-1")), j


def _tokenize_content(data: bytes) -> list[tuple[str, object]]:
    tokens: list[tuple[str, object]] = []
    i = 0
    while i < len(data):
        token, new_i = _parse_token(data, i)
        if token is None or new_i == i:
            i += 1
            continue
        tokens.append(token)
        i = new_i
    return tokens


def _emit(
    runs: list[TextRun],
    page: int,
    tm: tuple[float, float, float, float, float, float],
    text: str,
    font: str,
    size: float,
    seq: int,
) -> None:
    if text:
        runs.append(TextRun(page, float(tm[4]), float(tm[5]), text, font, size, seq))


def decode_content(
    data: bytes,
    font_map: dict[str, str],
    page_index: int,
    seq_offset: int = 0,
) -> tuple[list[TextRun], bool]:
    """Interpret the text operators the writer emits (and a little more)."""
    tokens = _tokenize_content(data)
    runs: list[TextRun] = []
    has_image = False
    font_name = "F1"
    font_size = 10.0
    leading = 0.0
    tm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    tlm = tm
    operands: list[tuple[str, object]] = []
    seq = seq_offset

    for kind, value in tokens:
        if kind != "op":
            operands.append((kind, value))
            continue
        op = str(value)
        if op == "BT":
            tm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            tlm = tm
        elif op == "Tf" and len(operands) >= 2:
            font_name = str(operands[-2][1])
            font_size = float(operands[-1][1])  # type: ignore[arg-type]
        elif op == "Tm" and len(operands) >= 6:
            nums = [float(item[1]) for item in operands[-6:]]  # type: ignore[arg-type]
            tm = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
            tlm = tm
        elif op == "Td" and len(operands) >= 2:
            tx = float(operands[-2][1])  # type: ignore[arg-type]
            ty = float(operands[-1][1])  # type: ignore[arg-type]
            tlm = (tlm[0], tlm[1], tlm[2], tlm[3], tlm[4] + tx, tlm[5] + ty)
            tm = tlm
        elif op == "TD" and len(operands) >= 2:
            tx = float(operands[-2][1])  # type: ignore[arg-type]
            ty = float(operands[-1][1])  # type: ignore[arg-type]
            leading = -ty
            tlm = (tlm[0], tlm[1], tlm[2], tlm[3], tlm[4] + tx, tlm[5] + ty)
            tm = tlm
        elif op == "T*":
            tlm = (tlm[0], tlm[1], tlm[2], tlm[3], tlm[4], tlm[5] - leading)
            tm = tlm
        elif op == "TL" and operands:
            leading = float(operands[-1][1])  # type: ignore[arg-type]
        elif op in ("Tj", "'", '"'):
            if op in ("'", '"'):
                tlm = (tlm[0], tlm[1], tlm[2], tlm[3], tlm[4], tlm[5] - leading)
                tm = tlm
            if operands and operands[-1][0] == "string":
                _emit(
                    runs, page_index, tm, str(operands[-1][1]),
                    font_map.get(font_name, font_name), font_size, seq,
                )
                seq += 1
        elif op == "TJ" and operands and operands[-1][0] == "array":
            parts: list[str] = []
            for item_kind, item_value in operands[-1][1]:  # type: ignore[union-attr]
                if item_kind == "string":
                    parts.append(str(item_value))
                elif item_kind == "number" and float(item_value) < -100:  # type: ignore[arg-type]
                    parts.append(" ")
            _emit(
                runs, page_index, tm, "".join(parts),
                font_map.get(font_name, font_name), font_size, seq,
            )
            if parts:
                seq += 1
        elif op == "Do":
            has_image = True
        operands = []
    return runs, has_image


def _first_ref(text: str, key: str) -> int:
    match = re.search(rf"/{key}\s+(\d+)\s+0\s+R", text)
    if not match:
        raise PdfParseError(f"missing /{key} reference")
    return int(match.group(1))


def _font_map(page_dict: str, objs: dict[int, PdfObject]) -> dict[str, str]:
    match = re.search(r"/Font\s*<<(.*?)>>", page_dict, re.S)
    if not match:
        return {}
    mapping: dict[str, str] = {}
    for name, ref in re.findall(r"/(\w+)\s+(\d+)\s+0\s+R", match.group(1)):
        font_obj = objs.get(int(ref))
        if font_obj:
            base = re.search(r"/BaseFont\s*/([\w\-]+)", font_obj.dict_text)
            mapping[name] = base.group(1) if base else name
    return mapping


def _decode_pdf(
    data: bytes,
) -> tuple[list[TextRun], list[bool], list[float], dict[str, str]]:
    objs = parse_pdf_objects(data)
    catalog = next(
        (obj for obj in objs.values() if "/Type /Catalog" in obj.dict_text), None
    )
    if catalog is None:
        raise PdfParseError("no catalog object")
    pages_obj = objs[_first_ref(catalog.dict_text, "Pages")]
    kids = [int(ref) for ref in re.findall(r"(\d+)\s+0\s+R", pages_obj.dict_text)]

    all_runs: list[TextRun] = []
    image_flags: list[bool] = []
    heights: list[float] = []
    seq_offset = 0
    for page_index, page_num in enumerate(kids):
        page = objs[page_num]
        content_obj = objs[_first_ref(page.dict_text, "Contents")]
        content = content_obj.stream or b""
        font_map = _font_map(page.dict_text, objs)
        media = re.search(
            r"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]",
            page.dict_text,
        )
        height = float(media.group(4)) if media else 792.0
        runs, has_image = decode_content(content, font_map, page_index, seq_offset)
        seq_offset += len(runs)
        all_runs.extend(runs)
        image_flags.append(has_image)
        heights.append(height)
    return all_runs, image_flags, heights, _extract_info(objs)


# ---------------------------------------------------------------------------
# Layout: rows, XY-cut reading order, tables, boilerplate
# ---------------------------------------------------------------------------


def estimate_body_size(runs: Sequence[TextRun]) -> float:
    counts: Counter[float] = Counter()
    for run in runs:
        if run.text.strip():
            counts[round(run.size, 1)] += len(run.text)
    return counts.most_common(1)[0][0] if counts else 10.0


def group_rows(runs: Sequence[TextRun], y_tol: float = 2.5) -> list[Row]:
    rows: list[Row] = []
    for run in sorted(runs, key=lambda r: (r.page, -r.y, r.x, r.seq)):
        if rows and rows[-1].page == run.page and abs(rows[-1].y - run.y) <= y_tol:
            rows[-1].runs.append(run)
        else:
            rows.append(Row(run.page, run.y, [run]))
    for row in rows:
        row.runs.sort(key=lambda r: (r.x, r.seq))
    return rows


def _largest_gap(intervals: Sequence[tuple[float, float]]) -> tuple[float, float, float] | None:
    if len(intervals) < 2:
        return None
    ordered = sorted(intervals)
    merged: list[list[float]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 0.01:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    best: tuple[float, float, float] | None = None
    for (_, end_a), (start_b, _) in zip(merged, merged[1:]):
        gap = start_b - end_a
        if best is None or gap > best[0]:
            best = (gap, end_a, start_b)
    return best


def xy_cut(
    fragments: Sequence[Fragment],
    page_height: float = 792.0,
    min_h_gap: float = 12.0,
    min_v_gap: float = 28.0,
) -> list[Fragment]:
    """Recursive XY-cut.

    Split on the largest clean gap.  Vertical splits are preferred when the
    column gap dominates; horizontal splits win when a full-width element
    (a table, a footnote band) interrupts the page.  This is the difference
    between reading a two-column page left-to-right and reading it
    line-by-line across columns.
    """
    frags = [frag for frag in fragments if frag.text.strip()]
    if len(frags) <= 1:
        return frags

    horizontal = _largest_gap(
        [(frag.y - frag.size * 0.8, frag.y + frag.size * 0.2) for frag in frags]
    )
    vertical = _largest_gap([(frag.x0, frag.x1) for frag in frags])
    h_gap = horizontal[0] if horizontal else 0.0
    v_gap = vertical[0] if vertical else 0.0

    if vertical and v_gap >= min_v_gap and (
        not horizontal or h_gap < min_h_gap or v_gap >= 1.5 * h_gap
    ):
        left = [frag for frag in frags if frag.x1 <= vertical[1] + 0.01]
        right = [frag for frag in frags if frag.x0 >= vertical[2] - 0.01]
        if left and right and len(left) + len(right) == len(frags):
            return xy_cut(left, page_height, min_h_gap, min_v_gap) + xy_cut(
                right, page_height, min_h_gap, min_v_gap
            )

    if horizontal and h_gap >= min_h_gap:
        top = [frag for frag in frags if (frag.y - frag.size * 0.8) >= horizontal[2] - 0.01]
        bottom = [frag for frag in frags if (frag.y + frag.size * 0.2) <= horizontal[1] + 0.01]
        if top and bottom and len(top) + len(bottom) == len(frags):
            return xy_cut(top, page_height, min_h_gap, min_v_gap) + xy_cut(
                bottom, page_height, min_h_gap, min_v_gap
            )

    return sorted(frags, key=lambda frag: (-frag.y, frag.x0, frag.seq))


def _norm_line(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.lower().split()))


def detect_boilerplate(
    rows: Sequence[Row], page_height: float, page_count: int
) -> set[str]:
    """Normalized margin text that repeats on at least two pages."""
    if page_count < 2:
        return set()
    zone_rows = [
        row for row in rows
        if row.y > page_height - 55.0 or row.y < 55.0
    ]
    counts = Counter(_norm_line(row.text) for row in zone_rows)
    return {text for text, count in counts.items() if count >= 2}


def _x_signature(row: Row) -> list[float]:
    return [round(run.x, 1) for run in sorted(row.runs, key=lambda r: r.x)]


def _x_aligned(a: Row, b: Row, tolerance: float = 8.0) -> bool:
    xa, xb = _x_signature(a), _x_signature(b)
    return len(xa) == len(xb) and all(
        abs(left - right) <= tolerance for left, right in zip(xa, xb)
    )


def _build_table(group: Sequence[Row]) -> Block | None:
    if len(group) < 2:
        return None
    widths = {len(row.runs) for row in group}
    if len(widths) != 1:
        return None
    rows: list[list[str]] = []
    for row in sorted(group, key=lambda item: -item.y):
        cells = [run.text.strip() for run in sorted(row.runs, key=lambda r: r.x)]
        if len(cells) != len(group[0].runs):
            return None
        rows.append(cells)
    return Block(
        kind="table",
        rows=rows,
        page=group[0].page,
        y=group[0].y,
        x=group[0].x0,
    )


def detect_tables(
    rows: Sequence[Row], body_size: float
) -> tuple[list[Block], set[int]]:
    """Find runs of adjacent rows with aligned multi-cell text."""
    candidates = [
        row for row in rows
        if len(row.runs) >= 3 and max(run.size for run in row.runs) <= body_size + 0.6
    ]
    candidates.sort(key=lambda row: (row.page, -row.y))
    tables: list[Block] = []
    consumed: set[int] = set()
    index = 0
    while index < len(candidates):
        group = [candidates[index]]
        cursor = index + 1
        while cursor < len(candidates):
            previous, nxt = group[-1], candidates[cursor]
            if previous.page != nxt.page:
                break
            if previous.y - nxt.y > 20.0:
                break
            if len(nxt.runs) != len(group[0].runs):
                break
            if not _x_aligned(group[0], nxt):
                break
            group.append(nxt)
            cursor += 1
        if len(group) >= 2:
            table = _build_table(group)
            if table is not None:
                tables.append(table)
                consumed.update(id(row) for row in group)
        index = cursor if cursor > index else index + 1
    return tables, consumed


def is_heading(fragment: Fragment, body_size: float) -> bool:
    text = fragment.text.strip()
    if not text or len(text) > 90:
        return False
    return fragment.size >= body_size * 1.15 or (
        fragment.bold and fragment.size >= body_size * 1.05
    )


_LIST_RE = re.compile(r"^(?:[-*+]|\u2022)\s+|^\d+[.)]\s+")


def is_list_item(text: str) -> bool:
    return bool(_LIST_RE.match(text.strip()))


def strip_list_marker(text: str) -> str:
    return _LIST_RE.sub("", text.strip(), count=1).strip()


def build_text_blocks(
    fragments: Sequence[Fragment],
    body_size: float,
    level_map: dict[float, int] | None = None,
) -> list[Block]:
    blocks: list[Block] = []
    if level_map is None:
        heading_sizes = sorted(
            {
                round(fragment.size, 1)
                for fragment in fragments
                if is_heading(fragment, body_size)
            },
            reverse=True,
        )
        level_map = {size: index + 1 for index, size in enumerate(heading_sizes)}

    index = 0
    while index < len(fragments):
        fragment = fragments[index]
        text = fragment.text.strip()
        if not text:
            index += 1
            continue
        if is_heading(fragment, body_size):
            blocks.append(
                Block(
                    kind="heading",
                    text=text,
                    level=level_map.get(round(fragment.size, 1), 2),
                    page=fragment.page,
                    y=fragment.y,
                    x=fragment.x0,
                )
            )
            index += 1
        elif is_list_item(text):
            items: list[str] = []
            while index < len(fragments):
                candidate = fragments[index]
                if not is_list_item(candidate.text.strip()):
                    break
                if is_heading(candidate, body_size):
                    break
                items.append(strip_list_marker(candidate.text.strip()))
                index += 1
            blocks.append(
                Block(
                    kind="list",
                    items=items,
                    page=fragment.page,
                    y=fragment.y,
                    x=fragment.x0,
                )
            )
        else:
            parts = [text]
            cursor = index + 1
            while cursor < len(fragments):
                nxt = fragments[cursor]
                if nxt.page != fragment.page:
                    break
                if is_heading(nxt, body_size) or is_list_item(nxt.text.strip()):
                    break
                gap = fragments[cursor - 1].y - nxt.y
                if gap > max(18.0, 1.8 * nxt.size):
                    break
                if abs(nxt.x0 - fragment.x0) > 40.0:
                    break
                parts.append(nxt.text.strip())
                cursor += 1
            blocks.append(
                Block(
                    kind="paragraph",
                    text=" ".join(parts),
                    page=fragment.page,
                    y=fragment.y,
                    x=fragment.x0,
                )
            )
            index = cursor
    return blocks


def insert_tables(blocks: list[Block], tables: Sequence[Block]) -> list[Block]:
    for table in tables:
        insertion = len(blocks)
        for index, block in enumerate(blocks):
            if block.page == table.page and block.y < table.y - 1.0:
                insertion = index
                break
        blocks.insert(insertion, table)
    return blocks


def parse_pdf(data: bytes) -> ParsedDoc:
    """Structure-aware parse of the PDF subset emitted by this lab."""
    runs, image_flags, heights, info = _decode_pdf(data)
    body_size = estimate_body_size(runs)
    rows = group_rows(runs)
    page_count = len(heights)
    page_height = heights[0] if heights else 792.0
    boilerplate = detect_boilerplate(rows, page_height, page_count)
    blocks: list[Block] = []
    warnings: list[str] = []

    page_layouts: list[tuple[list[Fragment], list[Block]]] = []
    for page_index in range(page_count):
        page_rows = [
            row for row in rows
            if row.page == page_index and _norm_line(row.text) not in boilerplate
        ]
        tables, consumed = detect_tables(page_rows, body_size)
        layout_rows = [row for row in page_rows if id(row) not in consumed]
        fragments = [frag for row in layout_rows for frag in row.fragments()]
        ordered = xy_cut(fragments, page_height)
        page_layouts.append((ordered, tables))

    heading_sizes = sorted(
        {
            round(fragment.size, 1)
            for ordered, _ in page_layouts
            for fragment in ordered
            if is_heading(fragment, body_size)
        },
        reverse=True,
    )
    level_map = {size: index + 1 for index, size in enumerate(heading_sizes)}
    for ordered, tables in page_layouts:
        page_blocks = build_text_blocks(ordered, body_size, level_map)
        blocks.extend(insert_tables(page_blocks, tables))

    if page_count > 1 and not boilerplate:
        warnings.append("no repeated margin text was removed")
    return ParsedDoc(blocks, page_count, info, runs, "pdf", warnings)


def naive_text(runs: Sequence[TextRun]) -> str:
    """Text in content-stream order, newline when the baseline changes.

    This is the shape of a naive extractor: every character is retained, but
    columns and table cells have no structural relation.
    """
    lines: list[str] = []
    current: list[str] = []
    last_page: int | None = None
    last_y: float | None = None
    for run in sorted(runs, key=lambda item: item.seq):
        if run.page != last_page:
            if current:
                lines.append(" ".join(current))
                current = []
            if lines:
                lines.append("")
            last_page = run.page
            last_y = run.y
        elif last_y is not None and abs(run.y - last_y) > 2.5:
            if current:
                lines.append(" ".join(current))
                current = []
            last_y = run.y
        current.append(run.text)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def classify_pdf(data: bytes) -> PdfProfile:
    """Decide whether a PDF needs OCR, without running OCR."""
    runs, image_flags, heights, _ = _decode_pdf(data)
    pages = len(heights)
    text_chars = sum(len(run.text) for run in runs)
    image_pages = sum(1 for flag in image_flags if flag)
    if pages == 0:
        return PdfProfile(0, 0, 0, "empty", ["no pages"])
    if text_chars == 0 and image_pages > 0:
        return PdfProfile(
            pages, 0, image_pages, "needs_ocr",
            ["no extractable text", "image-only page(s) present"],
        )
    if image_pages > 0 and text_chars < 25 * pages:
        return PdfProfile(
            pages, text_chars, image_pages, "needs_ocr",
            ["little extractable text", "image page(s) present"],
        )
    if image_pages > 0:
        return PdfProfile(
            pages, text_chars, image_pages, "mixed",
            ["native text present", "image page(s) still need OCR"],
        )
    return PdfProfile(
        pages, text_chars, 0, "native_text", ["text layer present"],
    )


# ---------------------------------------------------------------------------
# Markdown and HTML: the same structure model across formats
# ---------------------------------------------------------------------------


def parse_markdown(text: str) -> ParsedDoc:
    lines = text.splitlines()
    blocks: list[Block] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            blocks.append(
                Block(
                    kind="heading",
                    text=heading.group(2).strip(),
                    level=len(heading.group(1)),
                )
            )
            index += 1
            continue
        if stripped.startswith("|"):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [
                    cell.strip()
                    for cell in lines[index].strip().strip("|").split("|")
                ]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                blocks.append(Block(kind="table", rows=rows))
            continue
        if re.match(r"^[-*+]\s+", stripped):
            items: list[str] = []
            while index < len(lines) and re.match(r"^[-*+]\s+", lines[index].strip()):
                items.append(re.sub(r"^[-*+]\s+", "", lines[index].strip()))
                index += 1
            blocks.append(Block(kind="list", items=items))
            continue

        parts = [stripped]
        index += 1
        while index < len(lines):
            nxt = lines[index].strip()
            if not nxt or re.match(r"^(#{1,6})\s+|^[-*+]\s+|^\|", nxt):
                break
            parts.append(nxt)
            index += 1
        blocks.append(Block(kind="paragraph", text=" ".join(parts)))
    return ParsedDoc(blocks, 1, {}, [], "markdown")


class _HandbookHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.stack: list[tuple[str, int]] = []
        self.buffer: list[str] = []
        self.table: list[list[str]] | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.list_items: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush()
            self.stack.append(("heading", int(tag[1])))
        elif tag == "p":
            self._flush()
            self.stack.append(("paragraph", 0))
        elif tag in ("ul", "ol"):
            self._flush()
            self.list_items = []
        elif tag == "li":
            self._flush()
            self.stack.append(("list_item", 0))
        elif tag == "table":
            self._flush()
            self.table = []
        elif tag == "tr":
            self._flush()
            self.row = []
        elif tag in ("th", "td"):
            self._flush()
            self.cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li"):
            self._flush()
            if self.stack:
                self.stack.pop()
        elif tag in ("th", "td"):
            if self.row is not None and self.cell is not None:
                self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr":
            if self.table is not None and self.row is not None:
                self.table.append(self.row)
            self.row = None
        elif tag == "table":
            if self.table:
                self.blocks.append(Block(kind="table", rows=self.table))
            self.table = None
        elif tag in ("ul", "ol"):
            if self.list_items:
                self.blocks.append(Block(kind="list", items=self.list_items))
            self.list_items = None

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)
        else:
            self.buffer.append(data)

    def _flush(self) -> None:
        text = " ".join("".join(self.buffer).split())
        self.buffer = []
        if not text:
            return
        if self.stack:
            kind, level = self.stack[-1]
            if kind == "heading":
                self.blocks.append(Block(kind="heading", text=text, level=level))
            elif kind == "paragraph":
                self.blocks.append(Block(kind="paragraph", text=text))
            elif kind == "list_item" and self.list_items is not None:
                self.list_items.append(text)


def parse_html(text: str) -> ParsedDoc:
    parser = _HandbookHTMLParser()
    parser.feed(text)
    parser.close()
    return ParsedDoc(parser.blocks, 1, {}, [], "html")


# ---------------------------------------------------------------------------
# The fixture: one handbook, three renderings
# ---------------------------------------------------------------------------


def handbook_spec() -> dict[str, object]:
    return {
        "title": "Platform Reliability Handbook",
        "subtitle": "ACME Corp - Engineering Operations - Version 3.2",
        "sections": [
            {
                "heading": "1. Retention Policy",
                "paragraphs": [
                    "Application logs are retained for ninety days. Audit logs are "
                    "retained for seven years. Deletion requests are processed within "
                    "thirty days."
                ],
                "list": [
                    "Hot storage: 30 days",
                    "Warm storage: 90 days",
                    "Cold archive: 7 years",
                ],
            },
            {
                "heading": "2. Incident Severity",
                "paragraphs": [
                    "Severity is assigned by customer impact, not by internal effort. "
                    "The on-call engineer declares severity within five minutes of "
                    "detection."
                ],
                "table": {
                    "header": ["Severity", "Response time", "Escalation"],
                    "rows": [
                        ["SEV1", "15 minutes", "VP Engineering"],
                        ["SEV2", "1 hour", "Director of SRE"],
                        ["SEV3", "1 business day", "Team lead"],
                    ],
                },
            },
            {
                "heading": "3. Data Residency",
                "paragraphs": [
                    "EU customer data stays in the Frankfurt region. US customer data "
                    "stays in the Virginia region. Cross-region replication requires "
                    "written approval."
                ],
            },
            {
                "heading": "4. Access Review",
                "paragraphs": [
                    "Privileged access is reviewed every quarter. Reviewers must confirm "
                    "or revoke each grant. Unreviewed grants expire after fourteen "
                    "calendar days."
                ],
            },
            {
                "heading": "5. Quarterly Results",
                "paragraphs": [
                    "Revenue is reported by quarter. Regional totals are reconciled "
                    "before publication."
                ],
                "table": {
                    "header": ["Quarter", "Revenue", "Margin"],
                    "rows": [
                        ["Q1", "12.4M", "18%"],
                        ["Q2", "13.1M", "19%"],
                        ["Q3", "14.8M", "21%"],
                        ["Q4", "16.2M", "22%"],
                    ],
                },
            },
        ],
        "note": "Figures are unaudited and may change after the close.",
    }


def render_markdown(spec: dict[str, object]) -> str:
    parts: list[str] = [f"# {spec['title']}", "", str(spec["subtitle"]), ""]
    for section in spec["sections"]:  # type: ignore[union-attr]
        parts.append(f"## {section['heading']}")
        parts.append("")
        for paragraph in section.get("paragraphs", []):
            parts.append(paragraph)
            parts.append("")
        if section.get("list"):
            parts.extend(f"- {item}" for item in section["list"])
            parts.append("")
        if section.get("table"):
            table = section["table"]
            parts.append("| " + " | ".join(table["header"]) + " |")
            parts.append("| " + " | ".join("---" for _ in table["header"]) + " |")
            for row in table["rows"]:
                parts.append("| " + " | ".join(row) + " |")
            parts.append("")
    return "\n".join(parts).strip() + "\n"


def render_html(spec: dict[str, object]) -> str:
    parts: list[str] = ["<!doctype html><html><body>"]
    parts.append(f"<h1>{html.escape(str(spec['title']))}</h1>")
    parts.append(f"<p>{html.escape(str(spec['subtitle']))}</p>")
    for section in spec["sections"]:  # type: ignore[union-attr]
        parts.append(f"<h2>{html.escape(section['heading'])}</h2>")
        for paragraph in section.get("paragraphs", []):
            parts.append(f"<p>{html.escape(paragraph)}</p>")
        if section.get("list"):
            items = "".join(
                f"<li>{html.escape(item)}</li>" for item in section["list"]
            )
            parts.append(f"<ul>{items}</ul>")
        if section.get("table"):
            table = section["table"]
            header = "".join(
                f"<th>{html.escape(cell)}</th>" for cell in table["header"]
            )
            body_rows = []
            for row in table["rows"]:
                cells = "".join(f"<td>{html.escape(cell)}</td>" for cell in row)
                body_rows.append(f"<tr>{cells}</tr>")
            parts.append(
                f"<table><thead><tr>{header}</tr></thead><tbody>"
                + "".join(body_rows)
                + "</tbody></table>"
            )
    parts.append("</body></html>")
    return "\n".join(parts)


def render_handbook_pdf(spec: dict[str, object] | None = None) -> bytes:
    spec = spec or handbook_spec()
    sections = spec["sections"]  # type: ignore[assignment]
    pages = [PdfPage(), PdfPage()]

    page1 = pages[0]
    page1.text(72, 760, "ACME Corp - Internal Engineering Handbook", "F1", 8)
    page1.text(72, 30, "Confidential - do not distribute", "F1", 8)
    page1.text(540, 30, "Page 1 of 2", "F1", 8)
    page1.text(72, 710, str(spec["title"]), "F2", 22)
    page1.text(72, 690, str(spec["subtitle"]), "F1", 11)

    y = 650.0
    first = sections[0]
    page1.text(72, y, first["heading"], "F2", 14)
    y -= 22
    for line in wrap_text(first["paragraphs"][0], 460, 10):
        page1.text(72, y, line, "F1", 10)
        y -= 13
    y -= 6
    for item in first["list"]:
        page1.text(72, y, "- " + item, "F1", 10)
        y -= 13
    y -= 10
    second = sections[1]
    page1.text(72, y, second["heading"], "F2", 14)
    y -= 22
    for line in wrap_text(second["paragraphs"][0], 460, 10):
        page1.text(72, y, line, "F1", 10)
        y -= 13
    y -= 12
    rows = [second["table"]["header"]] + second["table"]["rows"]
    draw_table(page1, y, [72, 220, 380], rows)

    page2 = pages[1]
    page2.text(72, 760, "ACME Corp - Internal Engineering Handbook", "F1", 8)
    page2.text(72, 30, "Confidential - do not distribute", "F1", 8)
    page2.text(540, 30, "Page 2 of 2", "F1", 8)

    left: list[tuple[float, float, str, str, float]] = []
    right: list[tuple[float, float, str, str, float]] = []
    y_left = 710.0
    third = sections[2]
    left.append((y_left, 72, third["heading"], "F2", 14))
    y_left -= 22
    for line in wrap_text(third["paragraphs"][0], 220, 10):
        left.append((y_left, 72, line, "F1", 10))
        y_left -= 13
    y_left -= 10
    fourth = sections[3]
    left.append((y_left, 72, fourth["heading"], "F2", 14))
    y_left -= 22
    for line in wrap_text(fourth["paragraphs"][0], 220, 10):
        left.append((y_left, 72, line, "F1", 10))
        y_left -= 13

    y_right = 710.0
    fifth = sections[4]
    right.append((y_right, 330, fifth["heading"], "F2", 14))
    y_right -= 22
    for line in wrap_text(fifth["paragraphs"][0], 220, 10):
        right.append((y_right, 330, line, "F1", 10))
        y_right -= 13

    for line_y, line_x, text, font, size in sorted(
        left + right, key=lambda item: (-item[0], item[1])
    ):
        page2.text(line_x, line_y, text, font, size)

    rows_b = [fifth["table"]["header"]] + fifth["table"]["rows"]
    draw_table(page2, 430, [72, 250, 400], rows_b)
    page2.text(72, 340, str(spec["note"]), "F3", 9)

    return build_pdf(
        pages,
        info={
            "Title": str(spec["title"]),
            "Author": "ACME Corp",
            "Creator": "parse_lab.py",
            "CreationDate": "D:20261125000000Z",
        },
    )


def render_scanned_pdf() -> bytes:
    return build_pdf(
        [PdfPage(has_image=True)],
        info={"Title": "Scanned memo", "Author": "Scanner"},
    )


def render_mixed_pdf() -> bytes:
    page1 = PdfPage()
    page1.text(
        72, 700,
        "Native text page with a real text layer and enough characters to classify.",
        "F1", 12,
    )
    page2 = PdfPage(has_image=True)
    return build_pdf(
        [page1, page2],
        info={"Title": "Mixed scan", "Author": "Scanner"},
    )


# ---------------------------------------------------------------------------
# Chunk-ready output, retrieval simulation, and metrics
# ---------------------------------------------------------------------------


def render_table(rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    header = list(rows[0])
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_blocks(blocks: Sequence[Block]) -> str:
    out: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            out.append("#" * max(1, block.level) + " " + block.text)
        elif block.kind == "paragraph":
            out.append(block.text)
        elif block.kind == "list":
            out.extend("- " + item for item in block.items)
        elif block.kind == "table":
            out.append(render_table(block.rows))
        out.append("")
    return "\n".join(out).strip()


def heading_sequence(blocks: Sequence[Block]) -> list[str]:
    return [block.text for block in blocks if block.kind == "heading"]


def tables_from_blocks(blocks: Sequence[Block]) -> list[list[list[str]]]:
    return [block.rows for block in blocks if block.kind == "table"]


def chunk_blocks(blocks: Sequence[Block], max_chars: int = 420) -> list[str]:
    """Chunk by structure: heading path prefix, tables kept intact."""
    chunks: list[str] = []
    path: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            prefix = "[" + " > ".join(path) + "]\n" if path else ""
            chunks.append((prefix + "\n".join(current)).strip())
            current = []
            current_len = 0

    for block in blocks:
        if block.kind == "heading":
            flush()
            level = max(1, block.level)
            path = path[: level - 1] + [block.text]
            text = "#" * level + " " + block.text
        elif block.kind == "table":
            text = render_table(block.rows)
        elif block.kind == "list":
            text = "\n".join("- " + item for item in block.items)
        else:
            text = block.text

        if current and current_len + len(text) + 1 > max_chars:
            flush()
        current.append(text)
        current_len += len(text) + 1
        if block.kind == "table" and current_len > max_chars:
            flush()
    flush()
    return chunks


def chunk_fixed(text: str, max_chars: int = 420) -> list[str]:
    if not text:
        return []
    return [text[index:index + max_chars] for index in range(0, len(text), max_chars)]


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Small BM25, enough to show what structure does to ranking."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.tokens = [tokenize(doc) for doc in self.docs]
        self.avgdl = (
            sum(len(tokens) for tokens in self.tokens) / max(1, len(self.tokens))
        )
        self.df: Counter[str] = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))
        self.N = len(self.docs)
        self.k1 = k1
        self.b = b

    def score(self, query: str, index: int) -> float:
        terms = tokenize(query)
        tf = Counter(self.tokens[index])
        dl = len(self.tokens[index])
        total = 0.0
        for term in terms:
            if term not in tf:
                continue
            idf = math.log(
                1 + (self.N - self.df[term] + 0.5) / (self.df[term] + 0.5)
            )
            denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            total += idf * tf[term] * (self.k1 + 1) / denom
        return total

    def rank(self, query: str) -> list[int]:
        return sorted(range(self.N), key=lambda index: (-self.score(query, index), index))


def association_distance(text: str, anchor: str, answer: str) -> int | None:
    low = text.lower()
    anchor_positions = [
        match.start() for match in re.finditer(re.escape(anchor.lower()), low)
    ]
    answer_positions = [
        match.start() for match in re.finditer(re.escape(answer.lower()), low)
    ]
    if not anchor_positions or not answer_positions:
        return None
    return min(
        abs(anchor_pos - answer_pos)
        for anchor_pos in anchor_positions
        for answer_pos in answer_positions
    )


def association_hit(text: str, anchor: str, answer: str, window: int) -> bool:
    distance = association_distance(text, anchor, answer)
    return distance is not None and distance <= window


def contains_hit(text: str, anchor: str, answer: str) -> bool:
    low = text.lower()
    return anchor.lower() in low and answer.lower() in low


def default_queries() -> list[dict[str, object]]:
    return [
        {
            "query": "What is the response time for SEV1?",
            "anchor": "SEV1",
            "answer": "15 minutes",
            "window": 20,
        },
        {
            "query": "Who is the escalation contact for SEV2?",
            "anchor": "SEV2",
            "answer": "Director of SRE",
            "window": 20,
        },
        {
            "query": "What is the revenue for Q4?",
            "anchor": "Q4",
            "answer": "16.2M",
            "window": 20,
        },
        {
            "query": "What is the revenue for Q2?",
            "anchor": "Q2",
            "answer": "13.1M",
            "window": 20,
        },
        {
            "query": "How long are audit logs retained?",
            "anchor": "audit logs",
            "answer": "seven years",
            "window": 80,
        },
        {
            "query": "Which region stores EU customer data?",
            "anchor": "EU customer data",
            "answer": "Frankfurt",
            "window": 80,
        },
        {
            "query": "How often is privileged access reviewed?",
            "anchor": "privileged access",
            "answer": "every quarter",
            "window": 80,
        },
        {
            "query": "How long are application logs retained?",
            "anchor": "Retention Policy",
            "answer": "ninety days",
            "window": 100,
        },
    ]


def evaluate_retrieval(
    chunks: Sequence[str], queries: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    index = BM25(chunks)
    results: list[dict[str, object]] = []
    for query in queries:
        ranking = index.rank(str(query["query"]))
        top = chunks[ranking[0]] if ranking else ""
        results.append(
            {
                "query": query["query"],
                "top_index": ranking[0] if ranking else -1,
                "association": association_hit(
                    top,
                    str(query["anchor"]),
                    str(query["answer"]),
                    int(query["window"]),  # type: ignore[arg-type]
                ),
                "contains": contains_hit(
                    top, str(query["anchor"]), str(query["answer"])
                ),
                "distance": association_distance(
                    top, str(query["anchor"]), str(query["answer"])
                ),
                "top3": any(
                    association_hit(
                        chunks[index],
                        str(query["anchor"]),
                        str(query["answer"]),
                        int(query["window"]),  # type: ignore[arg-type]
                    )
                    for index in ranking[:3]
                ),
            }
        )
    return results


def pairwise_order_accuracy(text: str, anchors: Sequence[str]) -> float:
    positions = {anchor: text.find(anchor) for anchor in anchors}
    pairs = 0
    correct = 0
    for left in range(len(anchors)):
        for right in range(left + 1, len(anchors)):
            a, b = anchors[left], anchors[right]
            if positions[a] < 0 or positions[b] < 0:
                continue
            pairs += 1
            if positions[a] < positions[b]:
                correct += 1
    return correct / pairs if pairs else 1.0


def table_cell_accuracy(
    actual_tables: Sequence[Sequence[Sequence[str]]],
    expected_tables: Sequence[Sequence[Sequence[str]]],
) -> tuple[int, int]:
    expected = [
        cell.strip() for table in expected_tables for row in table for cell in row
    ]
    actual = [
        cell.strip() for table in actual_tables for row in table for cell in row
    ]
    correct = sum(
        1
        for index, cell in enumerate(expected)
        if index < len(actual) and actual[index] == cell
    )
    return correct, len(expected)


def cell_text_recall(
    text: str, expected_tables: Sequence[Sequence[Sequence[str]]]
) -> tuple[int, int]:
    expected = [
        cell.strip() for table in expected_tables for row in table for cell in row
    ]
    present = sum(1 for cell in expected if cell and cell in text)
    return present, len(expected)


def jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------


LOSSES = [
    "font styling beyond heading detection (bold/italic body text)",
    "merged table cells, spans, and row groups",
    "table captions linked to their tables",
    "footnotes linked to the sentence that cites them",
    "hyperlinks and cross-references such as 'see section 4'",
    "images, charts, and vector figures (deferred to 34h)",
    "exact reading order in arbitrary layouts; XY-cut is a heuristic",
    "running headers that carry section names (removed as boilerplate)",
    "hyphenation across lines and justified-word spacing",
    "ligatures and encodings outside WinAnsi",
    "RTL scripts, math formulas, superscripts, and subscripts",
    "PDF accessibility tags (the PDF/UA structure tree)",
    "scanned pages, which need OCR (34b)",
]

BOILERPLATE_LINES = [
    "ACME Corp - Internal Engineering Handbook",
    "Confidential - do not distribute",
    "Page 1 of 2",
    "Page 2 of 2",
]

ORDER_ANCHORS = [
    "EU customer data stays",
    "region. US customer data",
    "Virginia region. Cross-region",
    "requires written approval",
    "Privileged access is reviewed",
    "Reviewers must confirm",
    "Unreviewed grants expire",
    "calendar days",
    "Revenue is reported",
    "totals are reconciled",
    "unaudited and may change",
]


def _mark(value: bool) -> str:
    return "hit" if value else "miss"


def _mean(values: Sequence[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def _leak_count(text: str, lines: Sequence[str]) -> int:
    return sum(1 for line in lines if line in text)


def run_lab() -> dict[str, object]:
    spec = handbook_spec()
    pdf = render_handbook_pdf(spec)
    doc = parse_pdf(pdf)
    naive = naive_text(doc.runs)
    structured = render_blocks(doc.blocks)

    expected_headings = [str(spec["title"])] + [
        section["heading"] for section in spec["sections"]  # type: ignore[union-attr]
    ]
    expected_tables = []
    for section in spec["sections"]:  # type: ignore[union-attr]
        if section.get("table"):
            table = section["table"]
            expected_tables.append([table["header"]] + table["rows"])

    headings = heading_sequence(doc.blocks)
    actual_tables = tables_from_blocks(doc.blocks)
    cell_correct, cell_total = table_cell_accuracy(actual_tables, expected_tables)
    naive_cell_correct, _ = table_cell_accuracy([], expected_tables)
    naive_cell_text, _ = cell_text_recall(naive, expected_tables)

    rows = group_rows(doc.runs)
    boilerplate = detect_boilerplate(rows, 792.0, doc.pages)
    removed_lines = sum(1 for row in rows if _norm_line(row.text) in boilerplate)

    structured_order = pairwise_order_accuracy(structured, ORDER_ANCHORS)
    naive_order = pairwise_order_accuracy(naive, ORDER_ANCHORS)

    queries = default_queries()
    structured_chunks = chunk_blocks(doc.blocks, 420)
    naive_chunks = chunk_fixed(naive, 420)
    structured_results = evaluate_retrieval(structured_chunks, queries)
    naive_results = evaluate_retrieval(naive_chunks, queries)

    native_profile = classify_pdf(pdf)
    scanned_profile = classify_pdf(render_scanned_pdf())
    mixed_profile = classify_pdf(render_mixed_pdf())

    markdown_doc = parse_markdown(render_markdown(spec))
    html_doc = parse_html(render_html(spec))
    markdown_headings = heading_sequence(markdown_doc.blocks)
    html_headings = heading_sequence(html_doc.blocks)
    markdown_tables = tables_from_blocks(markdown_doc.blocks)
    html_tables = tables_from_blocks(html_doc.blocks)
    md_cells, _ = table_cell_accuracy(markdown_tables, expected_tables)
    html_cells, _ = table_cell_accuracy(html_tables, expected_tables)

    print("=" * 78)
    print("TOPIC 34a - DOCUMENT PARSING LAB")
    print("=" * 78)
    print()
    print("1. PDF extraction")
    print(f"   pages: {doc.pages}")
    print(f"   text runs: {len(doc.runs)}")
    print(f"   characters: {sum(len(run.text) for run in doc.runs)}")
    print(
        f"   info: Title={doc.info.get('Title')!r} "
        f"Author={doc.info.get('Author')!r}"
    )
    print(f"   body font size: {estimate_body_size(doc.runs):.1f}")
    print()

    print("2. Native text vs OCR decision")
    for name, profile in (
        ("native", native_profile),
        ("scanned", scanned_profile),
        ("mixed", mixed_profile),
    ):
        print(
            f"   {name:<8} decision={profile.decision:<12} "
            f"pages={profile.pages} chars={profile.text_chars} "
            f"image_pages={profile.image_pages}"
        )
        print(f"            reasons: {', '.join(profile.reasons)}")
    print()

    print("3. Structure recovery (structure-aware parse)")
    print(f"   headings detected: {len(set(headings) & set(expected_headings))}/{len(expected_headings)}")
    print(f"   heading order accuracy: {pairwise_order_accuracy(structured, expected_headings):.3f}")
    print(f"   table cells recovered: {cell_correct}/{cell_total}")
    print(f"   boilerplate lines removed: {removed_lines}")
    print(f"   list items: {sum(len(block.items) for block in doc.blocks if block.kind == 'list')}")
    print(f"   reading-order accuracy (page 2 anchors): {structured_order:.3f}")
    print()

    print("4. Naive extraction vs structure-aware parse")
    print(f"   naive characters: {len(naive)}")
    print(f"   structured characters: {len(structured)}")
    print(f"   naive headings: 0/{len(expected_headings)}")
    print(f"   naive table cells recovered: {naive_cell_correct}/{cell_total}")
    print(f"   naive table cell text present: {naive_cell_text}/{cell_total}")
    print(f"   naive boilerplate leaks: {_leak_count(naive, BOILERPLATE_LINES)}/{len(BOILERPLATE_LINES)}")
    print(f"   structured boilerplate leaks: {_leak_count(structured, BOILERPLATE_LINES)}/{len(BOILERPLATE_LINES)}")
    print(f"   naive reading-order accuracy: {naive_order:.3f}")
    print()

    print("5. Retrieval impact (BM25, top-1 chunk, association window)")
    print(f"   {'query':<46} {'naive':<7} {'struct'}")
    for query, naive_result, structured_result in zip(
        queries, naive_results, structured_results
    ):
        print(
            f"   {str(query['query'])[:46]:<46} "
            f"{_mark(bool(naive_result['association'])):<7} "
            f"{_mark(bool(structured_result['association']))}"
        )
    print(
        f"   association hit@1: naive "
        f"{_mean([bool(item['association']) for item in naive_results]):.3f}, "
        f"structured "
        f"{_mean([bool(item['association']) for item in structured_results]):.3f}"
    )
    print(
        f"   contains hit@1:    naive "
        f"{_mean([bool(item['contains']) for item in naive_results]):.3f}, "
        f"structured "
        f"{_mean([bool(item['contains']) for item in structured_results]):.3f}"
    )
    print(f"   chunks: naive {len(naive_chunks)}, structured {len(structured_chunks)}")
    print()

    print("6. Cross-format agreement")
    print(f"   markdown headings: {len(markdown_headings)}")
    print(f"   html headings: {len(html_headings)}")
    print(f"   heading Jaccard pdf/markdown: {jaccard(headings, markdown_headings):.3f}")
    print(f"   heading Jaccard pdf/html: {jaccard(headings, html_headings):.3f}")
    print(f"   table cells pdf/markdown: {md_cells}/{cell_total}")
    print(f"   table cells pdf/html: {html_cells}/{cell_total}")
    print()

    print("7. What was lost")
    for loss in LOSSES:
        print(f"   - {loss}")
    print()
    print("=" * 78)

    return {
        "pdf": pdf,
        "doc": doc,
        "naive": naive,
        "structured": structured,
        "headings": headings,
        "expected_headings": expected_headings,
        "cell_correct": cell_correct,
        "cell_total": cell_total,
        "naive_cell_correct": naive_cell_correct,
        "naive_cell_text": naive_cell_text,
        "structured_order": structured_order,
        "naive_order": naive_order,
        "queries": queries,
        "structured_chunks": structured_chunks,
        "naive_chunks": naive_chunks,
        "structured_results": structured_results,
        "naive_results": naive_results,
        "profiles": {
            "native": native_profile,
            "scanned": scanned_profile,
            "mixed": mixed_profile,
        },
        "markdown_doc": markdown_doc,
        "html_doc": html_doc,
        "removed_lines": removed_lines,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()

