"""Decide, for each disc, what value to propose and which flags apply.

Each flag is a pair (issue, details). A flag can be "blocking": a row with a blocking flag
is not written automatically and stays a placeholder for a person to review.
Flags that do not block (low OCR confidence, a table digit that was re-read and agrees
with the label) only put the row on the review list.
"""
import settings as S


def evaluate_plate(plate, reading):
    """Return one entry per plate-level issue and one per disc that has a grid position.

    Entry keys: roi, flags, blocking, candidate (label, antibiotic, diameter) and disc.
    """
    entries = []
    # A plate problem blocks every disc of the plate, except 'table header not found'
    # (the fixed table position worked, so it is only information).
    blocking_issues = [i for i in reading["issues"] if i[0] != "table header not found"]
    plate_blocked = bool(blocking_issues)
    for issue in reading["issues"]:
        entries.append(dict(roi="(plate)", flags=[issue], blocking=issue[0] != "table header not found",
                            candidate=None, disc=None))

    for disc in reading["discs"]:
        if "row" not in disc:
            continue
        roi = f"{plate}__denoised-y{disc['row']}-x{disc['col']}"
        flags, blocking = [], False
        color = disc["color"]
        label = S.COLOR_TO_LABEL.get(color)
        label_diameter = int(disc["diam"]) if disc["diam"].isdigit() else None
        table_row = disc["table"]

        def flag(issue, details, blocks=True):
            nonlocal blocking
            flags.append((issue, details))
            blocking = blocking or blocks

        if disc["status"] == "unknown_name":
            flag("antibiotic not in current file", f"label text '{disc['text']}' read as '{disc['name']}'")
        if disc["name"] in S.TYPO_NAMES:
            flag("antibiotic name looks like a typo in current file",
                 f"'{disc['name'].lower()}' is probably '{S.TYPO_NAMES[disc['name']]}'")
        if label is None:
            flag("unexpected label color", f"color '{color}', box color '{disc['box_color']}'")

        if table_row is None:
            flag("missing table row", f"no table row matched '{disc['name']}'")
        else:
            if disc["pair_how"] and disc["pair_how"].startswith("elimination"):
                flag("table row paired by elimination", disc["pair_how"])
            if table_row["res"] is None:
                flag("table result not recognised", f"table text '{table_row['res_raw']}'")
            elif label is not None and table_row["res"] != label:
                flag("color disagrees with table", f"color {label}, table {table_row['res']}")

            if table_row["diam"] is not None and label_diameter is not None and table_row["diam"] == label_diameter:
                pass                              # label and table agree
            elif (label_diameter is not None and table_row.get("diam_recheck") == label_diameter
                  and table_row.get("diam_recheck_conf", 0) >= S.OCR_CONFIDENCE_THRESHOLD):
                flag("table digit re-read agrees with label",
                     f"first table read '{table_row['diam_raw']}', crop re-read {table_row['diam_recheck']} "
                     f"(conf {table_row['diam_recheck_conf']:.2f}), label {label_diameter}", blocks=False)
            elif table_row["diam"] is None:
                flag("table diameter not a number", f"table text '{table_row['diam_raw']}'")
            else:
                flag("diameter differs", f"label {label_diameter}, table {table_row['diam']} "
                                         f"(crop re-read '{table_row.get('diam_recheck_raw')}')")
            if table_row["conf"] < S.OCR_CONFIDENCE_THRESHOLD:
                flag("OCR confidence below 0.9", f"table row min confidence {table_row['conf']:.2f}", blocks=False)

        if label_diameter is None:
            flag("label diameter not a number", f"label text '{disc['text']}'")
        if disc["conf"] < S.OCR_CONFIDENCE_THRESHOLD:
            flag("OCR confidence below 0.9", f"label '{disc['text']}' confidence {disc['conf']:.2f}", blocks=False)

        entries.append(dict(roi=roi, flags=flags, blocking=blocking or plate_blocked, disc=disc,
                            candidate=(label, disc["name"].lower(), label_diameter)))
    return entries
