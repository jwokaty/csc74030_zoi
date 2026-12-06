"""First pass: read the 16 disc labels and the result table of one SIRscan screenshot.

A screenshot has the plate on the left (16 discs, each with a colored label such as
"AM10 6") and a table on the right (antibiotic, result, diameter). The OCR text boxes
come from ocr_images.py. This module:

  1. reads the table rows,
  2. reads the disc labels and cleans OCR mistakes using the known antibiotic names,
  3. finds the color of each disc (label box color, or a magenta circle),
  4. puts the 16 discs on a 4 x 4 grid (row y, column x),
  5. pairs each disc with its table row, and re-reads a table digit from a zoomed
     crop when it disagrees with the label.

Nothing here decides what is written to the CSV; review_rules.py does that.
"""
import difflib
import json
import re
import unicodedata

import numpy as np
from matplotlib.colors import rgb_to_hsv
from PIL import Image
from scipy import ndimage

import settings as S

_ocr_engine = None


def get_ocr_engine():
    """Create the OCR engine once; it is only needed for re-reading small crops."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


# ---------------------------------------------------------------- small helpers

def normalize_word(text):
    """Lowercase letters only, accents removed: 'Résistant' -> 'resistant', 'N.read' -> 'nread'."""
    without_accents = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z]", "", without_accents.lower())


def plate_name_from_image(image_name):
    """'5.10.1. measured.jpg' -> '5_10_1'. Also handles the odd file '3.17.1. measured .jpg'."""
    stem = image_name.replace(" measured .jpg", "").replace(" measured.jpg", "")
    return stem.rstrip(".").replace(".", "_")


def hue_class(hue_degrees):
    for name, low, high in S.HUE_CLASSES:
        if low <= hue_degrees <= high:
            return name
    return "other"


def hue_sat_val(rgb_pixels):
    """rgb_pixels: array (..., 3) with values 0..1. Returns hue in degrees, saturation, value."""
    hsv = rgb_to_hsv(rgb_pixels)
    return hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]


def text_box(points, text, confidence):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return dict(text=text, conf=confidence, cx=sum(xs) / 4, cy=sum(ys) / 4,
                x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys))


def clean_diameter(raw_text):
    """Whole number in a table cell. Grid-line characters around the digits are ignored."""
    match = re.fullmatch(r"[\s\-—–_|.]*(\d{1,2})[\s\-—–_|.]*", raw_text.strip())
    return int(match.group(1)) if match else None


# ------------------------------------------------------------ antibiotic names

def match_known_name(token, known_names):
    """All ways to split token into (known name, rest). Letter O and zero count as equal in the name."""
    t = token.upper().replace(" ", "")
    matches = []
    for name in sorted(known_names, key=len, reverse=True):
        if len(t) < len(name):
            continue
        head, rest = t[:len(name)], t[len(name):]
        if all(a == b or {a, b} == {"O", "0"} for a, b in zip(head, name)):
            matches.append((name, rest.replace("O", "0")))
    return matches


def parse_disc_text(token, known_names):
    """Split a disc label such as 'AM106' or 'CR06' into (name, diameter text, status, text used).

    status is 'ok' (name is in the known list), 'unknown_name' or 'unparsed'.
    """
    cleaned = re.sub(r"^[^A-Za-z]+", "", token)          # drop stray leading characters such as '3' or '$'
    for candidate in dict.fromkeys([token, cleaned]):
        for name, rest in match_known_name(candidate, known_names):
            if re.fullmatch(r"\d{1,2}", rest):
                return name, rest, "ok", candidate
    match = re.fullmatch(r"([A-Z]+\d*?)(\d{1,2})", cleaned.upper().replace(" ", ""))
    if match and len(cleaned) >= 3:
        return match.group(1), match.group(2), "unknown_name", cleaned
    return None, None, "unparsed", token


# ------------------------------------------------------------------------ colors

def label_box_color(image, box, width):
    """Most common hue class among the colored pixels of the label box behind the text."""
    pad = int(0.003 * width)
    region = image[max(0, int(box["y0"]) - pad):int(box["y1"]) + pad,
                   max(0, int(box["x0"]) - pad):int(box["x1"]) + pad] / 255.0
    hue, sat, val = hue_sat_val(region)
    colored = (sat > S.LABEL_BOX_MIN_SATURATION) & (val > S.LABEL_BOX_MIN_VALUE)
    if colored.mean() < 0.10:
        return "none"
    classes = [hue_class(h) for h in hue[colored]]
    return max(set(classes), key=classes.count)


def find_magenta_circles(image, discs, plate_right_edge, width, height):
    """Mark discs whose circle is magenta ('not read').

    These discs still have a red label box, so the color must come from the circle:
    a magenta ring that encloses the left edge of the label. Sets disc['color'] and
    disc['magenta_px'] on every disc.
    """
    plate = image[:int(0.9 * height), :int(plate_right_edge)] / 255.0
    hue, sat, val = hue_sat_val(plate)
    magenta = (hue >= 270) & (hue <= 335) & (sat > S.RING_MIN_SATURATION) & (val > S.RING_MIN_VALUE)
    magenta = ndimage.binary_dilation(magenta, iterations=3)
    labeled, _ = ndimage.label(magenta, structure=np.ones((3, 3)))
    rings = []
    for index, area in enumerate(ndimage.find_objects(labeled), start=1):
        h = area[0].stop - area[0].start
        w = area[1].stop - area[1].start
        pixels = int((labeled[area] == index).sum())
        if min(h, w) >= 20 and pixels >= S.MAGENTA_MIN_PIXELS:
            rings.append((area[1].start, area[1].stop, area[0].start, area[0].stop, pixels))
    for disc in discs:
        x, y = disc["x0"], disc["cy"]
        enclosing = [r for r in rings if r[0] - 40 <= x <= r[1] + 40 and r[2] - 40 <= y <= r[3] + 40]
        if enclosing:
            smallest = min(enclosing, key=lambda r: (r[1] - r[0]) * (r[3] - r[2]))
            disc["magenta_px"], disc["color"] = smallest[4], "magenta"
        else:
            disc["magenta_px"], disc["color"] = 0, disc["box_color"]


# -------------------------------------------------------------- table re-reading

def reread_table_cell(image, row_y, column_x, width, height):
    """Read one table cell again from an enlarged crop. Returns (text, confidence)."""
    x0, x1 = int(column_x - 0.028 * width), int(min(width, column_x + 0.028 * width))
    y0, y1 = int(row_y - 0.011 * height), int(row_y + 0.011 * height)
    crop = Image.fromarray(image[max(0, y0):y1, max(0, x0):x1]).convert("RGB")
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
    pad = 30
    background = tuple(int(v) for v in np.median(np.array(crop).reshape(-1, 3), axis=0))
    canvas = Image.new("RGB", (crop.width + 2 * pad, crop.height + 2 * pad), background)
    canvas.paste(crop, (pad, pad))
    array = np.array(canvas)
    result, _ = get_ocr_engine()(array)
    if result:                                   # prefer the box with the most digits
        best = max(result, key=lambda r: sum(c.isdigit() for c in r[1]))
        return best[1].strip(), float(best[2])
    result, _ = get_ocr_engine()(array, use_det=False, use_cls=False, use_rec=True)
    return (result[0][0].strip(), float(result[0][1])) if result else ("", 0.0)


# ------------------------------------------------------------------- the table

def read_table(image, boxes, width, height, known_names):
    """Return (table rows, left edge of the table, plate-level issues, diameter column x)."""
    issues = []
    header_words = ("antibiotic", "antibiotique", "diameter", "diametre", "result")
    header = [b for b in boxes if b["cy"] < 0.05 * height and b["cx"] > 0.6 * width and
              max(difflib.SequenceMatcher(None, normalize_word(b["text"]), w).ratio() for w in header_words) > 0.6]
    antibiotic_header = [b for b in header if b["cx"] < 0.78 * width]
    if antibiotic_header:
        table_left = antibiotic_header[0]["cx"] - 0.06 * width
    else:
        table_left = 0.668 * width
        issues.append(("table header not found", "header text missing or misread (screenshot cropped); fixed table position used"))
    header_ids = {id(b) for b in header}

    in_table = sorted([b for b in boxes if b["cx"] >= table_left and 0.008 * height < b["cy"] < 0.8 * height
                       and id(b) not in header_ids], key=lambda b: b["cy"])
    lines, current = [], []
    for b in in_table:                           # text boxes at the same height form one table row
        if current and abs(b["cy"] - current[-1]["cy"]) > 0.012 * height:
            lines.append(current)
            current = []
        current.append(b)
    if current:
        lines.append(current)

    diameter_xs = [max(b["cx"] for b in line) for line in lines if len(line) >= 3]
    diameter_x = float(np.median(diameter_xs)) if diameter_xs else table_left + 0.28 * width

    table = []
    for line in lines:
        line = sorted(line, key=lambda b: b["cx"])
        if line[0]["cx"] > table_left + 0.12 * width:        # no antibiotic text in this row
            continue
        row = dict(cy=float(np.mean([b["cy"] for b in line])),
                   raw_boxes=[(b["text"], round(b["conf"], 3)) for b in line], notes=[])
        exact = [n for n, rest in match_known_name(line[0]["text"], known_names) if rest == ""]
        row["ab_raw"] = line[0]["text"]
        row["ab"] = exact[0] if exact else line[0]["text"].upper()
        diameter_boxes = [b for b in line[1:] if b["cx"] > table_left + 0.22 * width]
        result_boxes = [b for b in line[1:] if b["cx"] <= table_left + 0.22 * width]
        confidences = [line[0]["conf"]] + [b["conf"] for b in line[1:]]
        if diameter_boxes:
            row["diam_raw"] = diameter_boxes[0]["text"]
        else:                                    # the diameter cell was not detected: read it from a crop
            row["diam_raw"], confidence = reread_table_cell(image, row["cy"], diameter_x, width, height)
            confidences.append(confidence)
            row["notes"].append(f"diameter cell re-read from crop: '{row['diam_raw']}' conf {confidence:.2f}")
        row["res_raw"] = " ".join(b["text"] for b in result_boxes)
        close = difflib.get_close_matches(normalize_word(row["res_raw"]), S.RESULT_WORDS, n=1, cutoff=0.75)
        row["res"] = S.RESULT_WORDS[close[0]] if close else None
        row["conf"] = min(confidences)
        row["diam"] = clean_diameter(row["diam_raw"])
        table.append(row)
    return table, table_left, issues, diameter_x


# ------------------------------------------------------------- the disc labels

def read_disc_labels(boxes, table_left, width, height, known_names):
    """Disc labels are the text boxes left of the table that look like 'NAME + number'."""
    discs, other_text = [], []
    for b in (b for b in boxes if b["cx"] < table_left):
        name, diameter, status, cleaned = parse_disc_text(b["text"], known_names)
        if status == "unparsed":
            other_text.append(b)
        else:
            b.update(name=name, diam=diameter, status=status, cleaned=cleaned)
            discs.append(b)
    # A name and a number that OCR read as two boxes (for example 'F100' and '22') are joined.
    for name_box in [s for s in other_text if s["text"].upper() in known_names]:
        numbers = [s for s in other_text if re.fullmatch(r"\d{1,2}", s["text"])
                   and abs(s["cy"] - name_box["cy"]) < 0.01 * height and 0 < s["cx"] - name_box["cx"] < 0.06 * width]
        if numbers:
            number_box = numbers[0]
            discs.append(dict(name_box, text=name_box["text"] + " " + number_box["text"],
                              conf=min(name_box["conf"], number_box["conf"]), name=name_box["text"].upper(),
                              diam=number_box["text"], status="ok", cleaned=name_box["text"] + number_box["text"]))
            other_text = [x for x in other_text if x is not number_box and x is not name_box]
    return discs, other_text


def put_on_grid(discs):
    """Give each of 16 discs a row (y) and column (x), 0 = top / left. Returns True when the grid is 4 x 4."""
    if len(discs) != 16:
        return False
    by_height = sorted(discs, key=lambda d: d["cy"])
    gaps = sorted(range(15), key=lambda i: by_height[i + 1]["cy"] - by_height[i]["cy"], reverse=True)[:3]
    cuts = sorted(g + 1 for g in gaps)
    rows = [by_height[a:b] for a, b in zip([0] + cuts, cuts + [16])]
    if any(len(r) != 4 for r in rows):
        return False
    for row_number, row in enumerate(rows):
        for column_number, disc in enumerate(sorted(row, key=lambda d: d["cx"])):
            disc["row"], disc["col"] = row_number, column_number
    return True


def pair_with_table(discs, table):
    """Attach the table row with the same antibiotic name to each disc.

    A single disc and a single table row that are both left over are paired by
    elimination (this happens when OCR misreads one table name, for example 'IXS' for SXT).
    """
    for disc in discs:
        same_name = [t for t in table if t["ab"] == disc["name"]]
        disc["table"] = same_name[0] if len(same_name) == 1 else None
        disc["pair_how"] = "name" if len(same_name) == 1 else ("name-ambiguous" if same_name else None)
    used = {id(d["table"]) for d in discs if d["table"]}
    unpaired_discs = [d for d in discs if d["table"] is None and d["pair_how"] is None]
    unused_rows = [t for t in table if id(t) not in used]
    if len(unpaired_discs) == 1 and len(unused_rows) == 1:
        unpaired_discs[0]["table"] = unused_rows[0]
        unpaired_discs[0]["pair_how"] = f"elimination (table text '{unused_rows[0]['ab_raw']}')"


# ------------------------------------------------------------------ one plate

def read_plate(image_path, ocr_cache_path, known_names):
    """Read one screenshot. Returns a dict with discs, table rows, grid status and plate-level issues."""
    image = np.array(Image.open(image_path).convert("RGB"))
    height, width, _ = image.shape
    with open(ocr_cache_path) as handle:
        boxes = [text_box(points, text, confidence) for points, text, confidence in json.load(handle)]

    table, table_left, issues, diameter_x = read_table(image, boxes, width, height, known_names)
    discs, other_text = read_disc_labels(boxes, table_left, width, height, known_names)
    for disc in discs:
        disc["box_color"] = label_box_color(image, disc, width)
    find_magenta_circles(image, discs, table_left, width, height)

    grid_ok = put_on_grid(discs)
    if len(discs) != 16:
        issues.append(("disc count", f"{len(discs)} disc labels found instead of 16"))
    elif not grid_ok:
        issues.append(("unusual layout", "16 labels found but they do not form a 4x4 grid"))
    if len(table) != 16:
        issues.append(("table rows", f"{len(table)} table rows found instead of 16"))
    names = [d["name"] for d in discs]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        issues.append(("repeated antibiotic", f"repeated on plate: {', '.join(repeated)}"))

    pair_with_table(discs, table)
    for disc in discs:                           # a table digit that disagrees with the label is read a second time
        row = disc["table"]
        if row is not None and disc["diam"].isdigit() and row["diam"] != int(disc["diam"]):
            text, confidence = reread_table_cell(image, row["cy"], diameter_x, width, height)
            row["diam_recheck"], row["diam_recheck_raw"], row["diam_recheck_conf"] = clean_diameter(text), text, confidence
    return dict(width=width, height=height, discs=discs, table=table, grid_ok=grid_ok, issues=issues,
                table_left=table_left, other_text=[(b["text"], round(b["conf"], 3)) for b in other_text])
