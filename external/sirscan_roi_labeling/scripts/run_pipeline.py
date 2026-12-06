"""Step 2: read all screenshots and write the label table, the review list and the log.

Usage:
    python run_pipeline.py --labels roi_labels.csv --images IMAGE_DIR --ocr-cache CACHE_DIR --out OUT_DIR
                           [--apply-recovery] [--jobs N] [--plates 1_1_1,3_8_1]

Run ocr_images.py first. Outputs in OUT_DIR:

  roi_labels_auto.csv       the input table with placeholder rows filled in where the reading is safe,
                            plus review columns (review_status, review_issue, review_details, candidate,
                            min_ocr_confidence, check_first)
  review.csv                one line per issue found (a disc can have several)
  extraction_log.csv        raw OCR text, colors, table values and final values for every disc
  recovery_proposals.csv    proposed values for plates the first pass could not read completely

The input labels file is never changed. Rows that already have a label are kept as they are;
if the screenshot disagrees, the difference is listed in review.csv.
"""
import argparse
import multiprocessing
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # lets `python -I` find the other scripts

import settings as S
from review_rules import evaluate_plate
from sirscan_reading import plate_name_from_image, read_plate
from sirscan_recovery import grade_proposals, recover_plate

PLACEHOLDER = "0"
REVIEW_COLUMNS = ["review_status", "review_issue", "review_details", "candidate", "min_ocr_confidence", "check_first"]
LOG_COLUMNS = ["plate", "roi", "raw_ocr_label_text", "cleaned_text", "label_ocr_conf", "antibiotic_from_label",
               "diameter_from_label", "box_color", "magenta_circle_px", "final_color", "table_antibiotic_raw",
               "table_result_raw", "table_diameter_raw", "table_result_mapped", "table_diameter",
               "table_row_min_conf", "pairing", "notes", "final_label", "final_antibiotic", "final_diameter",
               "row_status"]
# Lower number = needs attention sooner. A row with several issues gets the most urgent status.
STATUS_RANK = {"plate problem": 0, "needs review": 1, "manual row differs": 2, "written - check": 3, "ok": 4}


# ------------------------------------------------------------------ reading

def read_one_plate(job):
    """Worker: first-pass reading and flag evaluation of one screenshot."""
    plate, image_path, cache_path, known_names = job
    reading = read_plate(image_path, cache_path, known_names)
    return plate, reading, evaluate_plate(plate, reading)


def read_all_plates(image_files, args, known_names):
    jobs = []
    for image_file in image_files:
        plate = plate_name_from_image(image_file)
        jobs.append((plate, os.path.join(args.images, image_file),
                     os.path.join(args.ocr_cache, image_file + ".json"), known_names))
    if args.jobs > 1:
        with multiprocessing.Pool(args.jobs) as pool:
            return {plate: (reading, entries) for plate, reading, entries in pool.imap_unordered(read_one_plate, jobs)}
    results = {}
    for number, job in enumerate(jobs, start=1):
        plate, reading, entries = read_one_plate(job)
        results[plate] = (reading, entries)
        print(f"first pass {number}/{len(jobs)}: {plate}", flush=True)
    return results


# --------------------------------------------------------------- first pass

def table_values(disc):
    table_row = disc["table"]
    if table_row is None:
        return ["", "", "", "", "", ""]
    return [table_row["ab_raw"], table_row["res_raw"], table_row["diam_raw"], table_row["res"] or "",
            table_row["diam"] if table_row["diam"] is not None else "", round(table_row["conf"], 3)]


def apply_first_pass(labels, results):
    """Fill placeholders where safe. Returns (new table, review items, log rows)."""
    table = labels.set_index("roi")
    review, log = [], []
    for plate, (reading, entries) in sorted(results.items()):
        for entry in entries:
            if entry["roi"] == "(plate)":
                issue, details = entry["flags"][0]
                status = "plate problem (all discs of this plate not written)" if entry["blocking"] else "info (plate still processed)"
                review.append(dict(plate=plate, roi="(plate)", issue=issue, details=details, status=status, candidate=""))
                continue
            roi, disc = entry["roi"], entry["disc"]
            label, antibiotic, diameter = entry["candidate"]
            existing = table.loc[roi]
            already_labeled = existing.label != PLACEHOLDER
            candidate_text = f"{label} {antibiotic} {diameter}"

            if already_labeled:
                final = (existing.label, existing.antibiotic, S.MANUAL_DIAMETER_FIXES.get(roi, existing.diameter))
                differs = (label, antibiotic, str(diameter)) != (existing.label, existing.antibiotic.lower(), existing.diameter)
                if differs and roi not in S.MANUAL_DIAMETER_FIXES:       # fixes are recorded separately
                    detail = (f"manual: {existing.label} {existing.antibiotic} {existing.diameter}; automatic: {candidate_text}; "
                              f"table: {disc['table']['res'] if disc['table'] else None} {disc['table']['diam_raw'] if disc['table'] else None}")
                    review.append(dict(plate=plate, roi=roi, issue="manual row differs from screenshot", details=detail,
                                       status="not overwritten; please edit manually", candidate=""))
                row_status = "kept existing"
            elif entry["blocking"]:
                final, row_status = None, "not written"
            else:
                table.loc[roi, ["label", "antibiotic", "diameter"]] = [label, antibiotic, str(diameter)]
                final, row_status = (label, antibiotic, str(diameter)), "written"

            for issue, details in entry["flags"]:
                if already_labeled and issue != "antibiotic name looks like a typo in current file":
                    continue                      # existing rows are only flagged for typos
                if already_labeled:
                    status, candidate = "for your manual edit (existing row kept)", ""
                elif entry["blocking"]:
                    status, candidate = "needs review (placeholder left)", candidate_text
                else:
                    status, candidate = "written, please check", ""
                review.append(dict(plate=plate, roi=roi, issue=issue, details=details, status=status, candidate=candidate))

            log.append([plate, roi, disc["text"], disc["cleaned"] if disc["cleaned"] != disc["text"] else "",
                        round(disc["conf"], 3), antibiotic, disc["diam"], disc["box_color"], disc["magenta_px"], disc["color"],
                        *table_values(disc), disc["pair_how"] or "",
                        " | ".join(disc["table"]["notes"]) if disc["table"] else "",
                        final[0] if final else "", final[1].lower() if final else "", final[2] if final else "", row_status])
    return table, review, log


# ----------------------------------------------------------------- recovery

def run_recovery(results, args, known_names):
    """Second attempt at plates with a blocking plate-level problem. Returns a list of proposed rows."""
    proposals = []
    problem_plates = sorted(p for p, (_, entries) in results.items()
                            if any(e["roi"] == "(plate)" and e["blocking"] for e in entries))
    for plate in problem_plates:
        image_file = next(f for f in os.listdir(args.images) if plate_name_from_image(f) == plate)
        recovery = recover_plate(os.path.join(args.images, image_file),
                                 os.path.join(args.ocr_cache, image_file + ".json"), known_names)
        if recovery["ok"]:
            proposals += grade_proposals(plate, recovery)
            print(f"recovery {plate}: 16 rows proposed", flush=True)
        else:
            print(f"recovery {plate}: failed ({recovery['reason']})", flush=True)
    return proposals


def apply_recovery(table, proposals):
    """Write 'strong' proposals into placeholder rows. Returns the roi list that was written."""
    written = []
    for p in proposals:
        usable = (p["evidence"].startswith("strong") and p["proposed_label"] and p["proposed_diameter"].isdigit()
                  and p["roi"] in table.index and table.loc[p["roi"], "label"] == PLACEHOLDER)
        if usable:
            table.loc[p["roi"], ["label", "antibiotic", "diameter"]] = [p["proposed_label"], p["proposed_antibiotic"], p["proposed_diameter"]]
            written.append(p["roi"])
    return written


# ------------------------------------------------------------ review columns

def row_status_from(review_status):
    if review_status.startswith("needs review"):
        return "needs review"
    if review_status.startswith(("not overwritten", "for your manual edit", "applied in")):
        return "manual row differs"
    return "written - check"


def add_review_columns(table, review, log, recovered_rois):
    """One row per roi with a status, all issues, all details and (for unwritten rows) a candidate."""
    items = {}
    plate_problems = {}
    for r in review:
        if r["roi"] == "(plate)":
            if r["status"].startswith("plate problem"):
                plate_problems[r["plate"]] = r
        else:
            items.setdefault(r["roi"], []).append(r)
    log_by_roi = {row[1]: row for row in log}

    columns = {name: [] for name in REVIEW_COLUMNS}
    for roi, row in table.iterrows():
        plate = roi.split("__")[0]
        status, issues, details = "ok", [], []
        for r in items.get(roi, []):
            s = row_status_from(r["status"])
            if STATUS_RANK[s] < STATUS_RANK[status]:
                status = s
            issues.append(r["issue"])
            details.append(r["details"])
        if plate in plate_problems:
            status = "plate problem"
            issues.insert(0, plate_problems[plate]["issue"])
            details.insert(0, plate_problems[plate]["details"])
        if roi in recovered_rois:                 # filled by the recovery pass, graded strong
            status, issues, details = "ok", [], []

        candidate = ""
        if roi in log_by_roi and (status in ("needs review", "manual row differs") or (status == "plate problem" and row.label == PLACEHOLDER)):
            log_row = log_by_roi[roi]
            label = S.COLOR_TO_LABEL.get(log_row[9])
            if label and log_row[5] and log_row[6]:
                candidate = f"{label} {log_row[5]} {log_row[6]}"

        confidences = []
        if roi in log_by_roi:
            label_conf, table_conf = log_by_roi[roi][4], log_by_roi[roi][15]
            confidences = [float(v) for v in (label_conf, table_conf) if v != ""]
        lowest = min(confidences) if confidences else None
        columns["review_status"].append(status)
        columns["review_issue"].append("; ".join(dict.fromkeys(issues)))
        columns["review_details"].append(" | ".join(dict.fromkeys(details)))
        columns["candidate"].append(candidate)
        columns["min_ocr_confidence"].append("" if lowest is None else f"{lowest:.2f}")
        columns["check_first"].append("yes" if (status == "written - check" and lowest is not None
                                                 and lowest < S.CHECK_FIRST_CONFIDENCE) else "")
    for name in REVIEW_COLUMNS:
        table[name] = columns[name]
    return table


# ---------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="roi_labels.csv (never changed)")
    parser.add_argument("--images", required=True, help="folder with the *_measured.jpg screenshots")
    parser.add_argument("--ocr-cache", required=True, help="folder written by ocr_images.py")
    parser.add_argument("--out", required=True, help="folder for the output files")
    parser.add_argument("--apply-recovery", action="store_true",
                        help="write recovery proposals graded 'strong' into placeholder rows")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes for the first pass")
    parser.add_argument("--plates", default="", help="only these plates, comma separated (for tests)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False)
    known_names = {a.upper() for a in labels.antibiotic if a}
    image_files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(".jpg"))
    csv_plates = set(labels.roi.str.split("__").str[0])
    image_plates = {plate_name_from_image(f) for f in image_files}
    print(f"{len(image_files)} images, {len(csv_plates)} plates in the CSV; "
          f"CSV plates without image: {sorted(csv_plates - image_plates)}; images without CSV plate: {sorted(image_plates - csv_plates)}")
    if args.plates:
        wanted = set(args.plates.split(","))
        image_files = [f for f in image_files if plate_name_from_image(f) in wanted]

    results = read_all_plates(image_files, args, known_names)
    table, review, log = apply_first_pass(labels, results)

    for roi, diameter in S.MANUAL_DIAMETER_FIXES.items():          # decision by the project owner
        if roi in table.index and table.loc[roi, "label"] != PLACEHOLDER:
            review.append(dict(plate=roi.split("__")[0], roi=roi, issue="manual row corrected in new file",
                               details=f"diameter '{table.loc[roi, 'diameter']}' replaced by {diameter} (project owner's decision)",
                               status="applied in output only", candidate=""))
            table.loc[roi, "diameter"] = diameter

    proposals = run_recovery(results, args, known_names)
    recovered = apply_recovery(table, proposals) if args.apply_recovery else []
    table = add_review_columns(table, review, log, set(recovered))

    table.reset_index()[["roi", "label", "antibiotic", "diameter", "y", "x"] + REVIEW_COLUMNS].to_csv(
        os.path.join(args.out, "roi_labels_auto.csv"), index=False)
    pd.DataFrame([{**r, "details": r["details"] + (f"; candidate: {r['candidate']}" if r["candidate"] else "")} for r in review],
                 columns=["plate", "roi", "issue", "details", "status"]).to_csv(os.path.join(args.out, "review.csv"), index=False)
    pd.DataFrame(log, columns=LOG_COLUMNS).to_csv(os.path.join(args.out, "extraction_log.csv"), index=False)
    pd.DataFrame(proposals).to_csv(os.path.join(args.out, "recovery_proposals.csv"), index=False)

    print("review_status counts:", table.review_status.value_counts().to_dict())
    print("labels:", table[table.label != PLACEHOLDER].label.value_counts().to_dict(), "| placeholders left:", int((table.label == PLACEHOLDER).sum()))


if __name__ == "__main__":
    main()
