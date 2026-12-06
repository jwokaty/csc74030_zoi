# SIRscan ROI labels

These scripts fill in `roi_labels.csv` from the SIRscan screenshots (Dryad dataset
doi:10.5061/dryad.5dv41nsfj, 225 plates x 16 discs). They read the text and the colors
in each screenshot and compare every disc with the result table on the right.
`PROVENANCE.md` is the full record of what was done, including every decision.

Code and this README were written by Claude (Claude Sonnet 5.5).

## Files

| File | What it is |
|---|---|
| `scripts/ocr_images.py` | Step 1. Reads the text in every screenshot and saves it. |
| `scripts/run_pipeline.py` | Step 2. Reads discs and table, applies the rules, writes the CSV files. |
| `scripts/make_subset.py` | Step 3 (optional). Keeps only rows that need no more checking. |
| `scripts/settings.py` | All thresholds, colors, result words (English and French). |
| `scripts/sirscan_reading.py` | Reads one screenshot (first pass). |
| `scripts/review_rules.py` | Decides which rows are written and which are flagged. |
| `scripts/sirscan_recovery.py` | Second try for plates the first pass could not read completely. |
| `results/` | The files that were delivered (see "Results" below). |
| `PROVENANCE.md` | Method, thresholds, validation, decisions, hashes. |

## How to run

1. Install Python 3.12 and the packages: `pip install -r requirements.txt`
2. Unzip `images_measured.zip` into a folder (ignore the `__MACOSX` folder).
3. Read the screenshots (about 15 to 20 minutes; the results are saved, so you can stop and restart):
   `python scripts/ocr_images.py IMAGES OCR_CACHE`
4. Build the tables (about 10 to 20 minutes):
   `python scripts/run_pipeline.py --labels roi_labels.csv --images IMAGES --ocr-cache OCR_CACHE --out OUT --jobs 2`
   Add `--apply-recovery` to also write the recovered rows that are graded "strong".
5. Optional: `python scripts/make_subset.py OUT/roi_labels_auto.csv OUT/roi_labels_good.csv roi_labels.csv`

Your `roi_labels.csv` is never changed. The file name `3.17.1. measured .jpg` (with a space
before `.jpg`) is handled and belongs to plate `3_17_1`.

## Output columns (`roi_labels_auto.csv`)

The first six columns are the same as in `roi_labels.csv`. The review columns are:

- `review_status`:
  - `ok`: label and table agree, nothing to check.
  - `written - check`: the value was written, but OCR confidence was below 0.9.
  - `needs review`: not written; `candidate` shows the best reading.
  - `plate problem`: the whole plate was not written (wrong number of labels or table rows).
  - `manual row differs`: an existing row was kept, but the screenshot disagrees.
- `review_issue`, `review_details`: what was found.
- `candidate`: best reading for rows that were not written.
- `min_ocr_confidence`: lowest OCR confidence among the texts used for the row.
- `check_first`: `yes` for written rows with confidence below 0.7.

## Results

`results/` has the files that were delivered to the project owner. They were made from
these scripts plus manual work, so they cannot be recreated by running the scripts alone:

- The owner worked on `roi_labels_new.csv` by hand (124 rows filled, 2 rows corrected).
- Claude checked 34 recovered discs by eye in the screenshots and applied them. The scripts
  apply only recovered rows graded "strong"; the other recovered rows stay for manual review.
- `roi_labels_good.csv` is the subset of rows that need no further checking.

## Limits

- If the label and the table are misread in the same way, the row looks fine and is not flagged.
- The scripts were rewritten after the first working files were lost. They were checked
  against the delivered results (see `PROVENANCE.md`, decision D27).
