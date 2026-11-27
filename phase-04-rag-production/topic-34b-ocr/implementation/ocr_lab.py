"""Topic 34b - OCR lab.

A stdlib-only, deterministic OCR lab.  It does three things:

1. Renders text into a bitmap with a 5x7 font, optionally adding noise.
2. Segments and recognizes the bitmap with a tiny template matcher, then
   applies a documented confusion model to reproduce the systematic errors
   real OCR engines make.
3. Measures character/word error rates, reading order, retrieval impact,
   and the cost of caching parsed OCR output.

The point is not to replace Tesseract.  The point is to make the OCR failure
modes visible and measurable before they reach the index.

Run:

    python ocr_lab.py

ASCII-only output.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# A 5x7 bitmap font (uppercase + digits + a little punctuation)
# ---------------------------------------------------------------------------

_FONT_RAW = {
    "A": ".###./#...#/#...#/#####/#...#/#...#/#...#",
    "B": "####./#...#/#...#/####./#...#/#...#/####.",
    "C": ".###./#...#/#..../#..../#..../#...#/.###.",
    "D": "####./#...#/#...#/#...#/#...#/#...#/####.",
    "E": "#####/#..../#..../####./#..../#..../#####",
    "F": "#####/#..../#..../####./#..../#..../#....",
    "G": ".###./#...#/#..../#.###/#...#/#...#/.###.",
    "H": "#...#/#...#/#...#/#####/#...#/#...#/#...#",
    "I": "#####/..#../..#../..#../..#../..#../#####",
    "J": "..###/...#./...#./...#./...#./#..#./.##..",
    "K": "#...#/#..#./#.#../##.../#.#../#..#./#...#",
    "L": "#..../#..../#..../#..../#..../#..../#####",
    "M": "#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#",
    "N": "#...#/##..#/#.#.#/#..##/#...#/#...#/#...#",
    "O": ".###./#...#/#...#/#...#/#...#/#...#/.###.",
    "P": "####./#...#/#...#/####./#..../#..../#....",
    "Q": ".###./#...#/#...#/#...#/#.#.#/#..#./.##.#",
    "R": "####./#...#/#...#/####./#.#../#..#./#...#",
    "S": ".####/#..../#..../.###./....#/....#/####.",
    "T": "#####/..#../..#../..#../..#../..#../..#..",
    "U": "#...#/#...#/#...#/#...#/#...#/#...#/.###.",
    "V": "#...#/#...#/#...#/#...#/#...#/.#.#./..#..",
    "W": "#...#/#...#/#...#/#.#.#/#.#.#/#.#.#/.#.#.",
    "X": "#...#/#...#/.#.#./..#../.#.#./#...#/#...#",
    "Y": "#...#/#...#/.#.#./..#../..#../..#../..#..",
    "Z": "#####/....#/...#./..#../.#.../#..../#####",
    "0": ".###./#...#/#..##/#.#.#/##..#/#...#/.###.",
    "1": "..#../.##../..#../..#../..#../..#../.###.",
    "2": ".###./#...#/....#/...#./..#../.#.../#####",
    "3": "#####/...#./..#../...#./....#/#...#/.###.",
    "4": "...#./..##./.#.#./#..#./#####/...#./...#.",
    "5": "#####/#..../####./....#/....#/#...#/.###.",
    "6": "..##./.#.../#..../####./#...#/#...#/.###.",
    "7": "#####/....#/...#./..#../.#.../.#.../.#...",
    "8": ".###./#...#/#...#/.###./#...#/#...#/.###.",
    "9": ".###./#...#/#...#/.####/....#/...#./.##..",
    " ": "...../...../...../...../...../...../.....",
    ".": "...../...../...../...../...../.##../.##..",
    ",": "...../...../...../...../.##../.##../.#...",
    ":": "...../.##../.##../...../.##../.##../.....",
    "-": "...../...../...../#####/...../...../.....",
    "/": "....#/...#./...#./..#../.#.../#..../#....",
    "%": "##..#/##..#/...#./..#../.#.../#..##/#..##",
    "?": ".###./#...#/....#/...#./..#../...../..#..",
    "$": "..#../.####/#.#../.###./..#.#/####./..#..",
}

FONT: dict[str, list[list[int]]] = {
    char: [[1 if pixel == "#" else 0 for pixel in row] for row in raw.split("/")]
    for char, raw in _FONT_RAW.items()
}

# ---------------------------------------------------------------------------
# Deterministic RNG and bitmap helpers
# ---------------------------------------------------------------------------


class LCG:
    """Small deterministic RNG so runs are reproducible across machines."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 0x100000000

    def choice(self, items: list[str]) -> str:
        return items[int(self.random() * len(items)) % len(items)]


@dataclass
class Bitmap:
    width: int
    height: int
    rows: list[bytearray] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.rows:
            self.rows = [bytearray(self.width) for _ in range(self.height)]
        if len(self.rows) != self.height or any(len(row) != self.width for row in self.rows):
            raise ValueError("bitmap dimensions do not match rows")

    def get(self, x: int, y: int) -> int:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.rows[y][x]
        return 0

    def set(self, x: int, y: int, value: int = 1) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.rows[y][x] = 1 if value else 0

    def ink(self) -> int:
        return sum(sum(row) for row in self.rows)

    def digest(self) -> str:
        payload = b"".join(bytes(row) for row in self.rows)
        return hashlib.sha256(payload).hexdigest()


def blank_bitmap(width: int, height: int) -> Bitmap:
    return Bitmap(width, height)


def render_text(
    text: str,
    scale: int = 2,
    char_w: int = 6,
    char_h: int = 8,
    line_gap: int = 2,
    margin: int = 4,
) -> Bitmap:
    """Render uppercase text into a bitmap, one glyph per character cell."""
    lines = text.splitlines() or [""]
    cell_w = char_w * scale
    cell_h = char_h * scale
    line_step = cell_h + line_gap * scale
    width = margin * 2 + max(1, max(len(line) for line in lines)) * cell_w
    height = margin * 2 + len(lines) * line_step
    bitmap = blank_bitmap(width, height)

    for line_index, line in enumerate(lines):
        y0 = margin + line_index * line_step
        for col, char in enumerate(line):
            glyph = FONT.get(char.upper())
            if glyph is None:
                glyph = FONT["?"]
            x0 = margin + col * cell_w
            for gy, row in enumerate(glyph):
                for gx, pixel in enumerate(row):
                    if pixel:
                        for sy in range(scale):
                            for sx in range(scale):
                                bitmap.set(x0 + scale + gx * scale + sx, y0 + scale + gy * scale + sy)
    return bitmap


def render_columns(
    left: list[str],
    right: list[str],
    gutter: int = 20,
    scale: int = 2,
) -> Bitmap:
    left_bitmap = render_text("\n".join(left), scale=scale)
    right_bitmap = render_text("\n".join(right), scale=scale)
    height = max(left_bitmap.height, right_bitmap.height)
    width = left_bitmap.width + gutter + right_bitmap.width
    bitmap = blank_bitmap(width, height)
    for y in range(left_bitmap.height):
        for x in range(left_bitmap.width):
            if left_bitmap.get(x, y):
                bitmap.set(x, y, 1)
    offset = left_bitmap.width + gutter
    for y in range(right_bitmap.height):
        for x in range(right_bitmap.width):
            if right_bitmap.get(x, y):
                bitmap.set(offset + x, y, 1)
    return bitmap


def add_noise(bitmap: Bitmap, flip_prob: float, seed: int) -> Bitmap:
    """Salt-and-pepper noise, deterministic for a given seed."""
    if flip_prob <= 0:
        return bitmap
    rng = LCG(seed)
    noisy = Bitmap(bitmap.width, bitmap.height, [bytearray(row) for row in bitmap.rows])
    for y in range(noisy.height):
        for x in range(noisy.width):
            if rng.random() < flip_prob:
                noisy.rows[y][x] ^= 1
    return noisy


def despeckle(bitmap: Bitmap, min_neighbours: int = 2) -> Bitmap:
    """Remove isolated pixels -- the cheap denoise step before segmentation.

    A scanner speck in the gutter is enough to hide the column break, and a
    single speck inside a line becomes a phantom character.  Keeping ink only
    when it has neighbours removes most of both without eroding strokes.
    """
    cleaned = Bitmap(bitmap.width, bitmap.height, [bytearray(row) for row in bitmap.rows])
    for y in range(bitmap.height):
        for x in range(bitmap.width):
            if not bitmap.get(x, y):
                continue
            neighbours = sum(
                bitmap.get(x + dx, y + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if not (dx == 0 and dy == 0)
            )
            if neighbours >= min_neighbours:
                cleaned.set(x, y, 1)
    return cleaned


def majority_filter(bitmap: Bitmap, threshold: int = 5) -> Bitmap:
    """3x3 majority filter: removes isolated dust and fills isolated holes.

    This is the denoise step a scanner driver or OpenCV pipeline applies before
    layout analysis.  A pure majority vote erodes one-glyph-pixel diagonals at
    this scale, so the lab uses ``denoise`` for the actual pipeline.
    """
    cleaned = Bitmap(bitmap.width, bitmap.height)
    for y in range(bitmap.height):
        for x in range(bitmap.width):
            ink = sum(
                bitmap.get(x + dx, y + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
            cleaned.set(x, y, 1 if ink >= threshold else 0)
    return cleaned


def denoise(bitmap: Bitmap) -> Bitmap:
    """Remove dust and fill pin-holes without eroding thin strokes.

    Two conservative passes:
    * an ink pixel with no 4-connected ink neighbour is dust;
    * a background pixel with four 4-connected ink neighbours is a hole.

    This preserves 2-pixel diagonals that a 3x3 majority vote destroys, while
    still clearing the isolated flips produced by ``add_noise`` at low rates.
    """
    cleaned = Bitmap(bitmap.width, bitmap.height, [bytearray(row) for row in bitmap.rows])
    orthogonal = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for y in range(bitmap.height):
        for x in range(bitmap.width):
            if bitmap.get(x, y):
                neighbours = sum(bitmap.get(x + dx, y + dy) for dx, dy in orthogonal)
                if neighbours == 0:
                    cleaned.set(x, y, 0)
    source = Bitmap(bitmap.width, bitmap.height, [bytearray(row) for row in cleaned.rows])
    for y in range(bitmap.height):
        for x in range(bitmap.width):
            if source.get(x, y):
                continue
            neighbours = sum(source.get(x + dx, y + dy) for dx, dy in orthogonal)
            if neighbours == 4:
                cleaned.set(x, y, 1)
    return cleaned





# ---------------------------------------------------------------------------
# Segmentation and recognition
# ---------------------------------------------------------------------------


def ink_bands(
    bitmap: Bitmap,
    x0: int = 0,
    x1: int | None = None,
    y0: int = 0,
    y1: int | None = None,
    threshold: int = 2,
) -> list[tuple[int, int]]:
    """Horizontal ink bands (text lines) inside a region."""
    x1 = bitmap.width if x1 is None else x1
    y1 = bitmap.height if y1 is None else y1
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y in range(y0, y1):
        count = sum(bitmap.get(x, y) for x in range(x0, x1))
        if count >= threshold:
            if start is None:
                start = y
        elif start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, y1))

    merged: list[tuple[int, int]] = []
    for band in bands:
        if merged and band[0] - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], band[1])
        else:
            merged.append(band)
    return merged


def column_groups(
    bitmap: Bitmap,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    threshold: int = 2,
    merge_gap: int = 1,
) -> list[tuple[int, int]]:
    """Vertical ink groups (characters) inside a line band."""
    groups: list[tuple[int, int]] = []
    start: int | None = None
    for x in range(x0, x1):
        count = sum(bitmap.get(x, y) for y in range(y0, y1))
        if count >= threshold:
            if start is None:
                start = x
        elif start is not None:
            groups.append((start, x))
            start = None
    if start is not None:
        groups.append((start, x1))

    merged: list[tuple[int, int]] = []
    for group in groups:
        if merged and group[0] - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], group[1])
        else:
            merged.append(group)
    return merged


def crop_ink(
    bitmap: Bitmap, x0: int, x1: int, y0: int, y1: int
) -> list[list[int]]:
    rows = [[bitmap.get(x, y) for x in range(x0, x1)] for y in range(y0, y1)]
    while rows and not any(rows[0]):
        rows.pop(0)
    while rows and not any(rows[-1]):
        rows.pop()
    if not rows:
        return []
    width = len(rows[0])
    left = 0
    while left < width and not any(row[left] for row in rows):
        left += 1
    right = width
    while right > left and not any(row[right - 1] for row in rows):
        right -= 1
    return [row[left:right] for row in rows]


def resize_to_grid(
    crop: list[list[int]], width: int = 5, height: int = 7
) -> list[list[int]]:
    """Area-average a glyph crop into a 5x7 grid.

    Nearest-neighbour sampling breaks on thin strokes and punctuation, so each
    grid cell is the ink density of the source rectangle it covers.  A cell is
    on when at least half of it was ink, which keeps 2x-scaled strokes intact.
    """
    if not crop or not crop[0]:
        return [[0] * width for _ in range(height)]
    source_h = len(crop)
    source_w = len(crop[0])
    grid: list[list[int]] = []
    for gy in range(height):
        y0 = gy * source_h // height
        y1 = max(y0 + 1, (gy + 1) * source_h // height)
        row: list[int] = []
        for gx in range(width):
            x0 = gx * source_w // width
            x1 = max(x0 + 1, (gx + 1) * source_w // width)
            area = (y1 - y0) * (x1 - x0)
            ink = sum(
                crop[y][x] for y in range(y0, y1) for x in range(x0, x1)
            )
            row.append(1 if ink * 2 >= area else 0)
        grid.append(row)
    return grid


def _punctuation(
    crop: list[list[int]], band_height: int, y_offset: int
) -> str | None:
    """Classify tiny components by position, the way a human reads them."""
    if not crop or not crop[0] or band_height <= 0:
        return None
    height = len(crop)
    width = len(crop[0])
    if height > 0.45 * band_height:
        return None
    centre = (y_offset + height / 2) / band_height
    if width >= 2.5 * height:
        return "-" if 0.25 <= centre <= 0.75 else None
    if width > 0.60 * band_height:
        return None
    if centre >= 0.62:
        return "."
    if centre >= 0.45:
        return ":"
    return None


def match_glyph(
    crop: list[list[int]],
    band_height: int | None = None,
    y_offset: int = 0,
) -> tuple[str, float]:
    if band_height is not None:
        mark = _punctuation(crop, band_height, y_offset)
        if mark is not None:
            return mark, 0.90
    grid = resize_to_grid(crop)
    best_char = "?"
    best_distance = 36
    for char, template in FONT.items():
        if char == " ":
            continue
        distance = sum(
            1
            for y in range(7)
            for x in range(5)
            if grid[y][x] != template[y][x]
        )
        if distance < best_distance:
            best_distance = distance
            best_char = char
    confidence = 1.0 - best_distance / 35.0
    if confidence < 0.55:
        return "?", confidence
    return best_char, confidence


def recognize_line(
    bitmap: Bitmap, x0: int, x1: int, y0: int, y1: int
) -> str:
    groups = column_groups(bitmap, x0, x1, y0, y1)
    chars: list[str] = []
    previous_end: int | None = None
    band_height = max(1, y1 - y0)
    for group_x0, group_x1 in groups:
        if previous_end is not None and group_x0 - previous_end > 8:
            chars.append(" ")
        crop = crop_ink(bitmap, group_x0, group_x1, y0, y1)
        # Offset of the trimmed crop inside the line band, so punctuation can
        # be placed above or below the baseline instead of stretched to 5x7.
        ink_top = next(
            (
                offset
                for offset in range(band_height)
                if any(bitmap.get(x, y0 + offset) for x in range(group_x0, group_x1))
            ),
            0,
        )
        char, _ = match_glyph(crop, band_height, ink_top)
        chars.append(char)
        previous_end = group_x1
    return "".join(chars)


def ocr_region(
    bitmap: Bitmap, x0: int, x1: int, y0: int, y1: int
) -> list[str]:
    lines: list[str] = []
    for band in ink_bands(bitmap, x0, x1, y0, y1):
        text = recognize_line(bitmap, x0, x1, band[0], band[1]).strip()
        if text:
            lines.append(text)
    return lines


def find_gutter(
    bitmap: Bitmap, min_width: int = 10, margin: int = 4
) -> tuple[int, int] | None:
    """Find the widest blank vertical band that could be a column gutter."""
    blanks: list[tuple[int, int]] = []
    start: int | None = None
    for x in range(bitmap.width):
        count = sum(bitmap.get(x, y) for y in range(bitmap.height))
        if count == 0:
            if start is None:
                start = x
        elif start is not None:
            if x - start >= min_width and start > margin and x < bitmap.width - margin:
                blanks.append((start, x))
            start = None
    if (
        start is not None
        and bitmap.width - start >= min_width
        and start > margin
    ):
        blanks.append((start, bitmap.width))
    if not blanks:
        return None
    return max(blanks, key=lambda band: band[1] - band[0])


def ocr_bitmap(bitmap: Bitmap, column_aware: bool = True) -> list[str]:
    """OCR a bitmap, optionally treating column gutters as reading-order breaks."""
    if column_aware:
        gutter = find_gutter(bitmap)
        if gutter is not None:
            left = ocr_region(bitmap, 0, gutter[0], 0, bitmap.height)
            right = ocr_region(bitmap, gutter[1], bitmap.width, 0, bitmap.height)
            return left + right
    return ocr_region(bitmap, 0, bitmap.width, 0, bitmap.height)


# ---------------------------------------------------------------------------
# OCR error model
# ---------------------------------------------------------------------------


CONFUSIONS: dict[str, list[str]] = {
    "O": ["0", "Q", "D"],
    "0": ["O", "8"],
    "I": ["1", "L"],
    "1": ["I", "7"],
    "S": ["5"],
    "5": ["S"],
    "B": ["8"],
    "8": ["B"],
    "Z": ["2"],
    "2": ["Z"],
    "G": ["6"],
    "6": ["G"],
    "A": ["4"],
    "4": ["A"],
    "E": ["3"],
    "3": ["E"],
    "M": ["N"],
    "N": ["M"],
    "R": ["P"],
    "P": ["R"],
    "C": ["G"],
    "T": ["7"],
    "7": ["T"],
    "U": ["V"],
    "V": ["U"],
    "L": ["1"],
    "9": ["4"],
}

_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def corrupt_text(
    text: str,
    char_rate: float = 0.04,
    delete_rate: float = 0.01,
    insert_rate: float = 0.01,
    space_rate: float = 0.02,
    seed: int = 13,
) -> str:
    """Apply the systematic errors a real OCR engine makes.

    Substitutions use visually similar glyphs; deletions and insertions model
    segmentation mistakes; space errors model word-boundary loss.  This is a
    model, not a measurement of Tesseract.
    """
    rng = LCG(seed)
    out: list[str] = []
    for char in text:
        if char == "\n":
            out.append("\n")
            continue
        if char == " ":
            if rng.random() < space_rate:
                if rng.random() < 0.5:
                    continue
                out.append("  ")
                continue
            out.append(" ")
            continue
        if rng.random() < delete_rate:
            continue
        if rng.random() < insert_rate:
            out.append(rng.choice(list(_ALPHABET)))
        if rng.random() < char_rate:
            options = CONFUSIONS.get(char.upper())
            if options:
                out.append(rng.choice(options))
            else:
                out.append(rng.choice(list(_ALPHABET)))
        else:
            out.append(char)
    return "".join(out)


def ocr_page(
    bitmap: Bitmap,
    noise: float = 0.004,
    seed: int = 7,
    confusion_rate: float = 0.04,
    column_aware: bool = True,
) -> tuple[str, str]:
    """Return (template OCR text, final OCR text after the error model)."""
    noisy = denoise(add_noise(bitmap, noise, seed))
    base_lines = ocr_bitmap(noisy, column_aware=column_aware)
    base_text = "\n".join(base_lines)
    final_text = corrupt_text(
        base_text,
        char_rate=confusion_rate,
        delete_rate=confusion_rate * 0.25,
        insert_rate=confusion_rate * 0.25,
        space_rate=confusion_rate * 0.5,
        seed=seed + 1,
    )
    return base_text, final_text


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (char_left != char_right)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def character_error_rate(clean: str, ocr: str) -> float:
    if not clean:
        return 0.0 if not ocr else 1.0
    return levenshtein(clean, ocr) / len(clean)


def word_error_rate(clean: str, ocr: str) -> float:
    """Word-level Levenshtein divided by the number of reference words."""
    clean_words = tokenize(clean)
    ocr_words = tokenize(ocr)
    if not clean_words:
        return 0.0 if not ocr_words else 1.0
    previous = list(range(len(ocr_words) + 1))
    for i, word in enumerate(clean_words, start=1):
        current = [i]
        for j, other in enumerate(ocr_words, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (word != other)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1] / len(clean_words)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Z0-9]+", text.upper())


def word_accuracy(clean: str, ocr: str) -> float:
    clean_words = tokenize(clean)
    ocr_words = tokenize(ocr)
    if not clean_words:
        return 1.0
    correct = sum(1 for left, right in zip(clean_words, ocr_words) if left == right)
    return correct / len(clean_words)


# === APPEND ===

# ---------------------------------------------------------------------------
# Fixture: a two-column scanned policy page
# ---------------------------------------------------------------------------

LEFT_COLUMN = [
    "INCIDENT SEVERITY POLICY",
    "SEV1 RESPONSE TIME IS",
    "15 MINUTES. SEV2 IS",
    "60 MINUTES. AUDIT LOGS",
    "ARE KEPT 7 YEARS.",
    "EU DATA STAYS IN",
    "FRANKFURT.",
]

RIGHT_COLUMN = [
    "RETENTION POLICY",
    "APPLICATION LOGS ARE",
    "KEPT 90 DAYS.",
    "PRIVILEGED ACCESS IS",
    "REVIEWED QUARTERLY.",
    "BACKUPS ARE ENCRYPTED",
    "AT REST.",
]

LEFT_LINES = len(LEFT_COLUMN)


def fixture_text() -> str:
    return "\n".join(LEFT_COLUMN + RIGHT_COLUMN)


def fixture_bitmap() -> Bitmap:
    return render_columns(LEFT_COLUMN, RIGHT_COLUMN)


def split_columns(text: str, left_lines: int = LEFT_LINES) -> tuple[str, str]:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[:left_lines]), "\n".join(lines[left_lines:])


def column_chunks(text: str, left_lines: int = LEFT_LINES) -> list[str]:
    left, right = split_columns(text, left_lines)
    return [chunk for chunk in (left, right) if chunk]


def scanline_chunks(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def search_terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Small BM25 so OCR text can be compared on ranking, not vibes."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.tokens = [search_terms(doc) for doc in self.docs]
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
        terms = search_terms(query)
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
        return sorted(
            range(self.N), key=lambda index: (-self.score(query, index), index)
        )


def association_distance(text: str, anchor: str, answer: str) -> int | None:
    low = text.lower()
    anchor_hits = [match.start() for match in re.finditer(re.escape(anchor.lower()), low)]
    answer_hits = [match.start() for match in re.finditer(re.escape(answer.lower()), low)]
    if not anchor_hits or not answer_hits:
        return None
    return min(
        abs(anchor_pos - answer_pos)
        for anchor_pos in anchor_hits
        for answer_pos in answer_hits
    )


def association_hit(text: str, anchor: str, answer: str, window: int) -> bool:
    distance = association_distance(text, anchor, answer)
    return distance is not None and distance <= window


def answer_present(text: str, answer: str) -> bool:
    return answer.lower() in text.lower()


def answer_token_recall(text: str, answer: str) -> float:
    wanted = search_terms(answer)
    if not wanted:
        return 1.0
    available = set(search_terms(text))
    return sum(1 for token in wanted if token in available) / len(wanted)


def default_queries() -> list[dict[str, object]]:
    return [
        {
            "query": "What is the SEV1 response time?",
            "anchor": "SEV1",
            "answer": "15 MINUTES",
            "window": 35,
        },
        {
            "query": "What is the SEV2 response time?",
            "anchor": "SEV2",
            "answer": "60 MINUTES",
            "window": 35,
        },
        {
            "query": "How long are audit logs kept?",
            "anchor": "AUDIT LOGS",
            "answer": "7 YEARS",
            "window": 35,
        },
        {
            "query": "Which region stores EU data?",
            "anchor": "EU DATA",
            "answer": "FRANKFURT",
            "window": 35,
        },
        {
            "query": "How long are application logs retained?",
            "anchor": "APPLICATION LOGS",
            "answer": "90 DAYS",
            "window": 35,
        },
        {
            "query": "How often is privileged access reviewed?",
            "anchor": "PRIVILEGED ACCESS",
            "answer": "QUARTERLY",
            "window": 35,
        },
        {
            "query": "Where are backups encrypted?",
            "anchor": "BACKUPS",
            "answer": "AT REST",
            "window": 35,
        },
    ]


def evaluate_retrieval(
    chunks: list[str], queries: list[dict[str, object]] | None = None
) -> list[dict[str, object]]:
    queries = default_queries() if queries is None else queries
    index = BM25(chunks)
    results: list[dict[str, object]] = []
    for query in queries:
        ranking = index.rank(str(query["query"]))
        top_index = ranking[0] if ranking else -1
        top = chunks[top_index] if top_index >= 0 else ""
        anchor = str(query["anchor"])
        answer = str(query["answer"])
        window = int(query["window"])  # type: ignore[arg-type]
        results.append(
            {
                "query": query["query"],
                "top_index": top_index,
                "association": association_hit(top, anchor, answer, window),
                "exact": answer_present(top, answer),
                "token_recall": answer_token_recall(top, answer),
                "top3": any(
                    association_hit(chunks[index], anchor, answer, window)
                    for index in ranking[:3]
                ),
            }
        )
    return results


def hit_rate(results: list[dict[str, object]], key: str = "association") -> float:
    return (
        sum(1 for result in results if bool(result[key])) / len(results)
        if results
        else 0.0
    )


def answers_intact(text: str, queries: list[dict[str, object]] | None = None) -> int:
    queries = default_queries() if queries is None else queries
    return sum(1 for query in queries if answer_present(text, str(query["answer"])))


def pairwise_order_accuracy(text: str, anchors: list[str]) -> float:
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


def cross_order_accuracy(
    text: str, left_anchors: list[str], right_anchors: list[str]
) -> float:
    """Fraction of left-column anchors that appear before right-column anchors.

    Overall pairwise accuracy is forgiving because within-column pairs stay in
    order even when a scanline reader interleaves the two columns.  This metric
    isolates the cross-column inversions that break two-column documents.
    """
    pairs = 0
    correct = 0
    for left in left_anchors:
        for right in right_anchors:
            left_pos = text.find(left)
            right_pos = text.find(right)
            if left_pos < 0 or right_pos < 0:
                continue
            pairs += 1
            if left_pos < right_pos:
                correct += 1
    return correct / pairs if pairs else 1.0


# ---------------------------------------------------------------------------
# Edit accounting: what kind of errors did OCR make?
# ---------------------------------------------------------------------------


def edit_breakdown(clean: str, ocr: str) -> dict[str, int]:
    """Levenshtein backtrace, counting substitutions, insertions, deletions.

    Confusable substitutions are counted separately using the same table the
    error model uses, which is how a real OCR triage report separates
    '0 vs O' noise from segmentation failures.
    """
    rows = len(clean) + 1
    cols = len(ocr) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if clean[i - 1] == ocr[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    substitutions = insertions = deletions = confusable = 0
    i, j = len(clean), len(ocr)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and clean[i - 1] == ocr[j - 1]:
            i -= 1
            j -= 1
            continue
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions += 1
            left = clean[i - 1].upper()
            right = ocr[j - 1].upper()
            if right in CONFUSIONS.get(left, []):
                confusable += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return {
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "confusable": confusable,
    }


# ---------------------------------------------------------------------------
# OCR decision gate and cache/cost model
# ---------------------------------------------------------------------------


def ocr_decision(
    text_chars: int, image_pages: int, pages: int, native_threshold: int = 100
) -> tuple[str, list[str]]:
    """Decide whether pages need OCR, using the signals 34a extracts."""
    if pages <= 0:
        return "reject", ["empty document"]
    if text_chars >= native_threshold and image_pages == 0:
        return "native_text", ["text layer present"]
    if text_chars == 0 and image_pages > 0:
        return "needs_ocr", ["no extractable text", "image-only page(s) present"]
    if text_chars > 0 and image_pages > 0:
        return "mixed", ["native text present", "image page(s) still need OCR"]
    if 0 < text_chars < native_threshold:
        return "review", ["text layer too thin to trust"]
    return "needs_ocr", ["no text layer"]


def ocr_cache_key(
    data: bytes,
    dpi: int = 300,
    language: str = "eng",
    engine: str = "tesseract-5.4",
    parser_version: str = "1",
) -> str:
    """Cache key for parsed OCR output.

    Everything that can change the output belongs in the key: the bytes, the
    render DPI, the language pack, the engine version, and the pipeline
    version.  Hashing the bytes means identical re-uploads hit the cache.
    """
    digest = hashlib.sha256()
    digest.update(data)
    digest.update(f"|dpi={dpi}|lang={language}|engine={engine}".encode())
    digest.update(f"|parser={parser_version}".encode())
    return digest.hexdigest()


@dataclass
class CacheScenario:
    name: str
    pages_ocr: int
    cache_lookups: int
    hours: float
    per_doc_seconds: float
    saving: float


def simulate_cache(
    docs: int = 400,
    pages_per_doc: int = 6,
    cycles: int = 12,
    resubmit_rate: float = 0.35,
    identical_rate: float = 0.25,
    unchanged_page_rate: float = 0.70,
    ocr_seconds: float = 1.8,
    lookup_seconds: float = 0.002,
) -> list[CacheScenario]:
    """Compare no cache, document-level cache, and page-level cache.

    A cycle is one monthly re-ingest.  Document-level caching only helps when
    the whole file is byte-identical; page-level caching also helps when one
    page of a changed document is untouched.
    """
    total_pages = docs * pages_per_doc
    resubmitted_docs = int(docs * resubmit_rate)
    identical_docs = int(resubmitted_docs * identical_rate)
    changed_docs = resubmitted_docs - identical_docs

    no_cache_pages = total_pages + cycles * resubmitted_docs * pages_per_doc
    doc_cache_pages = total_pages + cycles * changed_docs * pages_per_doc
    changed_pages = changed_docs * pages_per_doc
    page_cache_pages = total_pages + cycles * int(
        changed_pages * (1 - unchanged_page_rate)
    )

    page_lookups = cycles * resubmitted_docs * pages_per_doc
    doc_lookups = cycles * resubmitted_docs

    scenarios = [
        ("no cache", no_cache_pages, 0),
        ("document cache", doc_cache_pages, doc_lookups),
        ("page cache", page_cache_pages, page_lookups),
    ]
    results: list[CacheScenario] = []
    baseline = no_cache_pages * ocr_seconds
    for name, pages_ocr, lookups in scenarios:
        seconds = pages_ocr * ocr_seconds + lookups * lookup_seconds
        results.append(
            CacheScenario(
                name=name,
                pages_ocr=pages_ocr,
                cache_lookups=lookups,
                hours=seconds / 3600,
                per_doc_seconds=pages_per_doc * ocr_seconds,
                saving=1 - seconds / baseline if baseline else 0.0,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------

OCR_LOSSES = [
    "character confusion: O/0, I/1/l, S/5, B/8, Z/2, G/6",
    "segmentation loss: broken or merged glyphs become '?' or two letters",
    "word-boundary loss: spaces inserted or deleted, so tokens no longer match",
    "layout loss: multi-column pages read across columns without a layout model",
    "fake reading order: a plausible sequence that mixes unrelated sections",
    "tables flattened into cell soup; row and column relations disappear",
    "headers and footers promoted into body text",
    "low-confidence text silently accepted instead of flagged",
    "language/script coverage gaps; mixed-script lines degrade sharply",
    "rotation, skew, and perspective not corrected before segmentation",
    "handwriting, equations, and check boxes treated as noise",
    "confidence scores not stored, so downstream cannot filter bad pages",
]


def _mark(value: bool) -> str:
    return "hit" if value else "miss"


def _mean(values: list[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def run_lab() -> dict[str, object]:
    page = fixture_bitmap()
    clean_text = fixture_text()

    template_text, final_text = ocr_page(page, noise=0.001, seed=7, confusion_rate=0.04)
    scan_text = "\n".join(
        ocr_bitmap(denoise(add_noise(page, 0.001, 7)), column_aware=False)
    )

    # 1. Layout
    gutter = find_gutter(page)
    template_lines = template_text.splitlines()
    scan_lines = scan_text.splitlines()

    order_left = [
        "INCIDENT SEVERITY",
        "SEV1 RESPONSE",
        "SEV2 IS",
        "AUDIT LOGS",
        "7 YEARS",
        "EU DATA",
        "FRANKFURT",
    ]
    order_right = [
        "RETENTION POLICY",
        "APPLICATION LOGS",
        "90 DAYS",
        "PRIVILEGED ACCESS",
        "QUARTERLY",
        "BACKUPS ARE",
        "AT REST",
    ]
    order_anchors = order_left + order_right
    column_order = pairwise_order_accuracy(template_text, order_anchors)
    scan_order = pairwise_order_accuracy(scan_text, order_anchors)
    column_cross = cross_order_accuracy(template_text, order_left, order_right)
    scan_cross = cross_order_accuracy(scan_text, order_left, order_right)

    # 2. Noise sweep: template matcher only
    noise_sweep: list[dict[str, float]] = []
    for noise in (0.0, 0.001, 0.002, 0.004, 0.008, 0.015):
        noisy = denoise(add_noise(page, noise, 7))
        lines = ocr_bitmap(noisy)
        text = "\n".join(lines)
        noise_sweep.append(
            {
                "noise": noise,
                "cer": character_error_rate(clean_text, text),
                "wer": word_error_rate(clean_text, text),
                "lines": len(lines),
                "gutter": 1 if find_gutter(noisy) is not None else 0,
            }
        )

    # 3. Error-model sweep on the template text
    error_sweep: list[dict[str, float]] = []
    for rate in (0.0, 0.02, 0.04, 0.08):
        text = corrupt_text(
            template_text,
            char_rate=rate,
            delete_rate=rate * 0.25,
            insert_rate=rate * 0.25,
            space_rate=rate * 0.5,
            seed=8,
        )
        edit = edit_breakdown(template_text, text)
        error_sweep.append(
            {
                "rate": rate,
                "cer": character_error_rate(template_text, text),
                "wer": word_error_rate(template_text, text),
                "substitutions": edit["substitutions"],
                "insertions": edit["insertions"],
                "deletions": edit["deletions"],
                "confusable": edit["confusable"],
                "answers": answers_intact(text) / len(default_queries()),
            }
        )

    # 4. Retrieval impact
    queries = default_queries()
    clean_chunks = column_chunks(clean_text)
    template_chunks = column_chunks(template_text)
    final_chunks = column_chunks(final_text)
    scan_chunks = scanline_chunks(scan_text)

    clean_results = evaluate_retrieval(clean_chunks, queries)
    template_results = evaluate_retrieval(template_chunks, queries)
    final_results = evaluate_retrieval(final_chunks, queries)
    scan_results = evaluate_retrieval(scan_chunks, queries)

    variants = [
        ("clean", clean_chunks, clean_results),
        ("template", template_chunks, template_results),
        ("final", final_chunks, final_results),
        ("scanline", scan_chunks, scan_results),
    ]

    # 5. Cache and cost
    cache = simulate_cache()
    sample = b"%PDF-1.4 scanned policy page"
    key_a = ocr_cache_key(sample)
    key_b = ocr_cache_key(sample)
    key_dpi = ocr_cache_key(sample, dpi=200)
    key_bytes = ocr_cache_key(sample + b" ")

    decisions = [
        ("native", ocr_decision(1268, 0, 2)),
        ("scanned", ocr_decision(0, 1, 1)),
        ("mixed", ocr_decision(74, 1, 2)),
        ("thin layer", ocr_decision(40, 0, 4)),
    ]

    print("=" * 78)
    print("TOPIC 34b - OCR LAB")
    print("=" * 78)
    print()

    print("1. Fixture and layout analysis")
    print(f"   bitmap: {page.width}x{page.height} px, ink pixels: {page.ink()}")
    print(f"   clean characters: {len(clean_text)}")
    print(f"   gutter found: {gutter}")
    print(
        f"   lines: clean {len(LEFT_COLUMN) + len(RIGHT_COLUMN)}, "
        f"template {len(template_lines)}, scanline {len(scan_lines)}"
    )
    print(f"   reading order accuracy: column {column_order:.3f}, scanline {scan_order:.3f}")
    print(f"   cross-column accuracy:  column {column_cross:.3f}, scanline {scan_cross:.3f}")
    print()

    print("2. Template OCR under scan noise (no confusion model)")
    print(f"   {'noise':<8} {'CER':>7} {'WER':>7} {'lines':>6} {'gutter':>7}")
    for row in noise_sweep:
        print(
            f"   {row['noise']:<8.3f} {row['cer']:>7.3f} {row['wer']:>7.3f} "
            f"{int(row['lines']):>6} {'yes' if row['gutter'] else 'no':>7}"
        )
    print()

    print("3. OCR error model (visual confusion + segmentation + spaces)")
    print(
        f"   {'rate':<7} {'CER':>7} {'WER':>7} {'sub':>5} {'ins':>5} "
        f"{'del':>5} {'conf':>5} {'answers':>8}"
    )
    for row in error_sweep:
        print(
            f"   {row['rate']:<7.2f} {row['cer']:>7.3f} {row['wer']:>7.3f} "
            f"{int(row['substitutions']):>5} {int(row['insertions']):>5} "
            f"{int(row['deletions']):>5} {int(row['confusable']):>5} "
            f"{row['answers']:>8.2f}"
        )
    print()

    print("4. Reading order damage")
    print("   clean order     : left column section, then right column section")
    print(f"   scanline order  : row 1 = {scan_lines[0][:52]!r}")
    print(f"                     row 2 = {scan_lines[1][:52]!r}")
    print()

    print("5. Retrieval impact (BM25 top-1 chunk, association window 35)")
    print(f"   {'query':<44} {'clean':<8} {'tmpl':<8} {'final':<8} {'scan'}")
    for clean_row, template_row, final_row, scan_row in zip(
        clean_results, template_results, final_results, scan_results
    ):
        print(
            f"   {str(clean_row['query'])[:44]:<44} "
            f"{_mark(bool(clean_row['association'])):<8} "
            f"{_mark(bool(template_row['association'])):<8} "
            f"{_mark(bool(final_row['association'])):<8} "
            f"{_mark(bool(scan_row['association']))}"
        )
    print(
        f"   association hit@1: clean {hit_rate(clean_results):.3f}, "
        f"template {hit_rate(template_results):.3f}, "
        f"final {hit_rate(final_results):.3f}, "
        f"scanline {hit_rate(scan_results):.3f}"
    )
    print(
        f"   exact answer hit@1: clean {hit_rate(clean_results, 'exact'):.3f}, "
        f"template {hit_rate(template_results, 'exact'):.3f}, "
        f"final {hit_rate(final_results, 'exact'):.3f}, "
        f"scanline {hit_rate(scan_results, 'exact'):.3f}"
    )
    print(
        f"   association hit@3: clean {hit_rate(clean_results, 'top3'):.3f}, "
        f"template {hit_rate(template_results, 'top3'):.3f}, "
        f"final {hit_rate(final_results, 'top3'):.3f}, "
        f"scanline {hit_rate(scan_results, 'top3'):.3f}"
    )
    print(
        f"   answers intact in text: clean {answers_intact(clean_text)}/"
        f"{len(queries)}, template {answers_intact(template_text)}/"
        f"{len(queries)}, final {answers_intact(final_text)}/{len(queries)}, "
        f"scanline {answers_intact(scan_text)}/{len(queries)}"
    )
    print(f"   chunks: {[(name, len(chunks)) for name, chunks, _ in variants]}")
    print()

    print("6. Cache and cost model")
    print(
        f"   inputs: 400 docs x 6 pages, 12 monthly cycles, "
        f"35% resubmitted, 25% identical, 70% pages unchanged"
    )
    print(f"   {'scenario':<16} {'pages OCR':>10} {'lookups':>9} {'hours':>8} {'saving':>8}")
    for scenario in cache:
        print(
            f"   {scenario.name:<16} {scenario.pages_ocr:>10} "
            f"{scenario.cache_lookups:>9} {scenario.hours:>8.2f} "
            f"{scenario.saving:>7.1%}"
        )
    print(f"   re-ingest latency per 6-page doc: {cache[0].per_doc_seconds:.1f}s OCR")
    print(f"   cache key stable for same bytes: {key_a == key_b}")
    print(f"   cache key changes with DPI: {key_a != key_dpi}")
    print(f"   cache key changes with bytes: {key_a != key_bytes}")
    print(f"   key prefix: {key_a[:16]}")
    print()

    print("7. OCR decision gate")
    for name, (decision, reasons) in decisions:
        print(f"   {name:<10} {decision:<10} {', '.join(reasons)}")
    print()

    print("8. What OCR loses")
    for loss in OCR_LOSSES:
        print(f"   - {loss}")
    print()
    print("=" * 78)

    return {
        "page": page,
        "clean_text": clean_text,
        "template_text": template_text,
        "final_text": final_text,
        "scan_text": scan_text,
        "gutter": gutter,
        "column_order": column_order,
        "scan_order": scan_order,
        "column_cross": column_cross,
        "scan_cross": scan_cross,
        "noise_sweep": noise_sweep,
        "error_sweep": error_sweep,
        "queries": queries,
        "variants": variants,
        "cache": cache,
        "decisions": decisions,
        "clean_results": clean_results,
        "template_results": template_results,
        "final_results": final_results,
        "scan_results": scan_results,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
