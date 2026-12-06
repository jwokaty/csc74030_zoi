"""Second pass for plates that the first pass could not read completely.

The first pass gives up on a plate when it finds the wrong number of disc labels (usually
15 because OCR missed one) or table rows (a header or stray character read as a row).
This module tries again with these extra steps:

  - ignore table rows that are only the header or a stray character,
  - match a garbled disc name to the one table name that has no disc yet (EPEF -> PEF),
  - look for a missing label again in an enlarged crop of the empty grid position,
  - if the label still cannot be read, take the antibiotic from the table by elimination,
  - handle screenshots whose table has no diameter column (the diameter then comes
    from the disc label only).

The result is a list of PROPOSED values with an evidence grade. Nothing is applied
without the grade allowing it (see run_pipeline.py).
"""
import difflib
import itertools
import json
import re

import numpy as np
from PIL import Image

import settings as S
from sirscan_reading import (clean_diameter, find_magenta_circles, get_ocr_engine, label_box_color,
                             match_known_name, normalize_word, parse_disc_text, reread_table_cell, text_box)

HEADER_WORDS = ("antibiotic", "antibiotique")


def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def map_result_word(raw_text):
    """Table result text -> label. Also accepts truncated words such as 'Susc' and 'Re'."""
    word = normalize_word(raw_text)
    close = difflib.get_close_matches(word, S.RESULT_WORDS, n=1, cutoff=0.75)
    if close:
        return S.RESULT_WORDS[close[0]]
    if word.startswith("susc"):
        return "susceptible"
    if word.startswith("inter"):
        return "intermediate"
    if word in ("re", "res", "resi", "resis"):
        return "resistant"
    return None


def read_table_tolerant(image, boxes, width, height, known_names):
    """Table reader that ignores header and junk rows and copes with a missing diameter column."""
    header = [b for b in boxes if b["cy"] < 0.05 * height and b["cx"] > 0.6 * width and
              max(similarity(normalize_word(b["text"]), w) for w in HEADER_WORDS + ("diameter", "diametre", "result", "mic")) > 0.6]
    antibiotic_header = [b for b in header if max(similarity(normalize_word(b["text"]), w) for w in HEADER_WORDS) > 0.6]
    table_left = (antibiotic_header[0]["cx"] - 0.06 * width) if antibiotic_header else 0.668 * width
    header_ids = {id(b) for b in header}
    in_table = sorted([b for b in boxes if b["cx"] >= table_left and 0.008 * height < b["cy"] < 0.8 * height
                       and id(b) not in header_ids], key=lambda b: b["cy"])
    lines, current = [], []
    for b in in_table:
        if current and abs(b["cy"] - current[-1]["cy"]) > 0.012 * height:
            lines.append(current)
            current = []
        current.append(b)
    if current:
        lines.append(current)

    has_diameter_column = any(b["cx"] > table_left + 0.22 * width for line in lines for b in line)
    diameter_xs = [max(b["cx"] for b in line) for line in lines if len(line) >= 3]
    diameter_x = float(np.median(diameter_xs)) if diameter_xs else table_left + 0.28 * width

    table, ignored = [], []
    for line in lines:
        line = sorted(line, key=lambda b: b["cx"])
        first = line[0]["text"]
        if not re.search(r"[A-Za-z]", first):
            ignored.append(first + " (not a name)")
            continue
        if max(similarity(normalize_word(first), w) for w in HEADER_WORDS) > 0.6:
            ignored.append(first)
            continue
        row = dict(cy=float(np.mean([b["cy"] for b in line])),
                   raw_boxes=[(b["text"], round(b["conf"], 3)) for b in line], notes=[])
        exact = [n for n, rest in match_known_name(first, known_names) if rest == ""]
        row["ab_raw"], row["ab"] = first, (exact[0] if exact else first.upper())
        diameter_boxes = [b for b in line[1:] if b["cx"] > table_left + 0.22 * width] if has_diameter_column else []
        result_boxes = [b for b in line[1:] if b not in diameter_boxes]
        confidences = [b["conf"] for b in line]
        if has_diameter_column and diameter_boxes:
            row["diam_raw"] = diameter_boxes[0]["text"]
        elif has_diameter_column:
            row["diam_raw"], confidence = reread_table_cell(image, row["cy"], diameter_x, width, height)
            confidences.append(confidence)
            row["notes"].append(f"diameter cell re-read from crop: '{row['diam_raw']}' conf {confidence:.2f}")
            if clean_diameter(row["diam_raw"]) is None:
                row["notes"].append("crop re-read was not a clean number: table diameter treated as unreadable")
        else:
            row["diam_raw"] = ""
            row["notes"].append("no diameter column visible in this screenshot")
        row["res_raw"] = " ".join(b["text"] for b in result_boxes)
        row["res"] = map_result_word(row["res_raw"])
        row["conf"] = min(confidences)
        row["diam"] = clean_diameter(row["diam_raw"]) if row["diam_raw"] else None
        table.append(row)
    return table, table_left, has_diameter_column, ignored


def match_garbled_names(discs, table, width, notes):
    """Fix disc names that are not in the table using table names that have no disc yet."""
    table_names = [t["ab"] for t in table]
    for _ in range(3):
        have = {d["name"] for d in discs}
        missing = [n for n in table_names if n not in have]
        suspects = [d for d in discs if d["name"] not in table_names]
        progress = False
        for disc in suspects:
            name = disc["name"].replace("0", "O")
            candidates = [m for m in missing if m in name or name in m]
            if len(candidates) == 1:
                notes.append(f"disc text '{disc['text']}' read as '{disc['name']}', matched to table name '{candidates[0]}'")
                disc["name_corrected_from"], disc["name"] = disc["name"], candidates[0]
                missing.remove(candidates[0])
                progress = True
            elif not candidates:
                # Text such as 'CA7' next to the real label 'CAZ27' is the writing on the paper disc.
                twins = [m for m in table_names if m in name or name in m]
                nearby = [x for x in discs if x is not disc and x["name"] in twins and abs(x["cx"] - disc["cx"]) < 0.06 * width]
                if nearby:
                    notes.append(f"stray text '{disc['text']}' next to label '{nearby[0]['text']}' ignored")
                    discs.remove(disc)
                    progress = True
        if not progress:
            break


def grid_with_gaps(discs):
    """Row and column for each disc when 12 to 16 are found. Returns the empty positions, or None if no grid fits."""
    count = len(discs)
    by_height = sorted(discs, key=lambda d: d["cy"])
    gaps = sorted(range(count - 1), key=lambda i: by_height[i + 1]["cy"] - by_height[i]["cy"], reverse=True)[:3]
    cuts = sorted(g + 1 for g in gaps)
    rows = [by_height[a:b] for a, b in zip([0] + cuts, cuts + [count])]
    if len(rows) != 4 or any(len(r) > 4 for r in rows):
        return None
    full_rows = [sorted(r, key=lambda d: d["cx"]) for r in rows if len(r) == 4]
    if not full_rows:
        return None
    column_x = [float(np.median([r[j]["cx"] for r in full_rows])) for j in range(4)]
    empty = []
    for row_number, row in enumerate(rows):
        row = sorted(row, key=lambda d: d["cx"])
        if len(row) == 4:
            columns = range(4)
        else:                                    # choose the columns that fit the discs best
            columns = min(itertools.permutations(range(4), len(row)),
                          key=lambda p: sum(abs(d["cx"] - column_x[c]) for d, c in zip(row, p)))
            row_y = float(np.median([d["cy"] for d in row]))
            empty += [(row_number, c, column_x[c], row_y) for c in set(range(4)) - set(columns)]
        for disc, column in zip(row, columns):
            disc["row"], disc["col"] = row_number, column
    return empty


def find_label_in_crop(image, position, expected_names, known_names, width, height):
    """Look for an antibiotic label in an enlarged crop around an empty grid position."""
    row_number, column_number, center_x, center_y = position
    x0, x1 = int(max(0, center_x - 0.10 * width)), int(min(width, center_x + 0.10 * width))
    y0, y1 = int(max(0, center_y - 0.04 * height)), int(center_y + 0.04 * height)
    for scale in (2, 3):
        crop = Image.fromarray(image[y0:y1, x0:x1]).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS)
        result, _ = get_ocr_engine()(np.array(crop))
        for points, text, confidence in (result or []):
            name, diameter, status, cleaned = parse_disc_text(text, known_names)
            if status == "ok" and name in expected_names:
                xs = [p[0] / scale + x0 for p in points]
                ys = [p[1] / scale + y0 for p in points]
                box = text_box([(x, y) for x, y in zip(xs, ys)], text, float(confidence))
                box.update(name=name, diam=diameter, status="ok", cleaned=cleaned, row=row_number, col=column_number,
                           recovered=f"label found in enlarged crop (x{scale})")
                return box
    return None


def recover_plate(image_path, ocr_cache_path, known_names):
    """Second attempt at one plate. Returns dict(ok, discs, table, notes, has_diameter_column) or dict(ok=False, reason)."""
    image = np.array(Image.open(image_path).convert("RGB"))
    height, width, _ = image.shape
    with open(ocr_cache_path) as handle:
        boxes = [text_box(points, text, confidence) for points, text, confidence in json.load(handle)]
    table, table_left, has_diameter_column, ignored = read_table_tolerant(image, boxes, width, height, known_names)
    notes = []
    if ignored:
        notes.append(f"table text '{', '.join(ignored)}' was read as a row and ignored")

    discs = []
    for b in (b for b in boxes if b["cx"] < table_left):
        name, diameter, status, cleaned = parse_disc_text(b["text"], known_names)
        if status != "unparsed":
            b.update(name=name, diam=diameter, status=status, cleaned=cleaned)
            discs.append(b)
    match_garbled_names(discs, table, width, notes)
    empty = grid_with_gaps(discs) if len(discs) >= 12 else None
    if empty is None:
        return dict(ok=False, reason=f"grid failed with {len(discs)} labels", notes=notes)

    expected = [t["ab"] for t in table if t["ab"] not in {d["name"] for d in discs}]
    still_empty = []
    for position in empty:
        found = find_label_in_crop(image, position, set(expected), known_names, width, height)
        if found:
            discs.append(found)
            expected.remove(found["name"])
            notes.append(f"slot y{position[0]}-x{position[1]}: {found['recovered']}: '{found['text']}'")
        else:
            still_empty.append(position)
    if len(still_empty) == 1 and len(expected) == 1:
        row_number, column_number, center_x, center_y = still_empty[0]
        table_row = next(t for t in table if t["ab"] == expected[0])
        discs.append(dict(text="", conf=0.0, cx=center_x, cy=center_y, x0=center_x - 0.03 * width, x1=center_x + 0.03 * width,
                          y0=center_y - 20, y1=center_y + 20, name=expected[0],
                          diam=str(table_row["diam"]) if table_row["diam"] is not None else "?",
                          status="ok", cleaned="", row=row_number, col=column_number, table_only=True))
        notes.append(f"slot y{row_number}-x{column_number}: label not found by OCR; "
                     f"antibiotic '{expected[0]}' taken from the table by elimination")
    elif still_empty:
        return dict(ok=False, reason=f"{len(still_empty)} empty positions could not be resolved ({expected})", notes=notes)

    for disc in discs:
        disc["box_color"] = "none" if disc.get("table_only") else label_box_color(image, disc, width)
    find_magenta_circles(image, discs, table_left, width, height)
    for disc in discs:
        same_name = [t for t in table if t["ab"] == disc["name"]]
        disc["table"] = same_name[0] if len(same_name) == 1 else None
    return dict(ok=True, discs=discs, table=table, notes=notes, has_diameter_column=has_diameter_column)


def grade_proposals(plate, recovery):
    """Turn a recovered plate into one proposed row per disc, with an evidence grade.

    strong    label and table agree on result and diameter
    medium    only one source is usable (no table row, no diameter column, or unreadable table digit)
    weak      the label itself was not read; values come from the table only
    conflict  label and table disagree, or the name is a known typo
    """
    rows = []
    for disc in recovery["discs"]:
        roi = f"{plate}__denoised-y{disc['row']}-x{disc['col']}"
        table_row = disc["table"]
        notes = []
        if disc.get("table_only"):
            label = table_row["res"] if table_row else None
        else:
            label = S.COLOR_TO_LABEL.get(disc["color"])
        diameter = disc["diam"]
        if disc.get("name_corrected_from"):
            notes.append(f"label text '{disc['text']}' read as '{disc['name_corrected_from']}', matched to table name")
        if disc.get("recovered"):
            notes.append(f"{disc['recovered']}: '{disc['text']}' (conf {disc['conf']:.2f})")

        if disc.get("table_only"):
            grade = "weak - label not read, values from table only"
            notes.append("label not found by OCR; values come from the table row only")
        elif label is None:
            grade = "conflict"
            notes.append(f"unexpected color '{disc['color']}'")
        elif table_row is None:
            grade = "medium - no table row, label only"
            notes.append("table row missing for this antibiotic")
        else:
            problems, unreadable = [], False
            if table_row["res"] is None:
                unreadable = True
                notes.append(f"table result unreadable ('{table_row['res_raw']}')")
            elif table_row["res"] != label:
                problems.append(f"color {label} vs table {table_row['res']}")
            if recovery["has_diameter_column"]:
                if table_row["diam"] is None:
                    unreadable = True
                    notes.append(f"table diameter unreadable ('{table_row['diam_raw']}')")
                elif not diameter.isdigit() or table_row["diam"] != int(diameter):
                    problems.append(f"diameter label {diameter} vs table {table_row['diam']}")
            if problems:
                grade = "conflict"
                notes += problems
            elif not recovery["has_diameter_column"]:
                grade = "medium - diameter from label only (no diameter column in this screenshot)"
            elif unreadable:
                grade = "medium - part of the table unreadable, label only"
            else:
                grade = "strong - label and table agree"
            if disc["conf"] < S.OCR_CONFIDENCE_THRESHOLD or table_row["conf"] < S.OCR_CONFIDENCE_THRESHOLD:
                notes.append(f"low OCR confidence (label {disc['conf']:.2f}, table {table_row['conf']:.2f})")
        if disc["name"] in S.TYPO_NAMES:
            grade = "conflict"
            notes.append("name is a known typo")
        rows.append(dict(plate=plate, roi=roi, proposed_label=label or "", proposed_antibiotic=disc["name"].lower(),
                         proposed_diameter=diameter, evidence=grade, notes=" | ".join(notes)))
    return rows
