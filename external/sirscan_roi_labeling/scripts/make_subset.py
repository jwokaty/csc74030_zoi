"""Step 3 (optional): keep only the rows that need no further checking.

A row is kept when it has a label and its review_status is "ok" or empty (empty means a
person resolved it by hand and cleared the status). The row corrected by the project
owner's decision (see settings.MANUAL_DIAMETER_FIXES) is kept as well. Rows that are still
placeholders, "written - check", "needs review", "plate problem" or "manual row differs"
are left out. Antibiotic names are written in lowercase.

Usage:
    python make_subset.py roi_labels_auto.csv roi_labels_good.csv [roi_labels.csv]

The output has the six columns of the original roi_labels.csv. Rows are written in the order
of the first file, or in the order of the original roi_labels.csv when it is given as a
third argument.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import settings as S


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    table = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
    labeled = table.label != "0"
    checked = table.review_status.isin(["ok", ""]) | table.roi.isin(S.MANUAL_DIAMETER_FIXES)
    subset = table[labeled & checked].copy()
    subset["antibiotic"] = subset.antibiotic.str.lower()
    if len(sys.argv) == 4:                                    # follow the row order of the original file
        original_order = pd.read_csv(sys.argv[3], dtype=str, keep_default_na=False).roi.tolist()
        subset = subset.set_index("roi").loc[[r for r in original_order if r in set(subset.roi)]].reset_index()
    subset[["roi", "label", "antibiotic", "diameter", "y", "x"]].to_csv(sys.argv[2], index=False)
    print(f"{len(subset)} of {len(table)} rows kept")


if __name__ == "__main__":
    main()
