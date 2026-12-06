"""Settings shared by all scripts. Change a value here and rerun to see its effect."""

# ---- OCR confidence -------------------------------------------------------------
# Text read with a lower confidence is flagged (the value is still used).
OCR_CONFIDENCE_THRESHOLD = 0.9
# Written rows below this confidence get check_first = "yes" in the output.
CHECK_FIRST_CONFIDENCE = 0.7

# ---- Color detection ------------------------------------------------------------
# A pixel counts as "colored" when its saturation and value (brightness) are above these.
LABEL_BOX_MIN_SATURATION = 0.45   # colored box behind the disc text
LABEL_BOX_MIN_VALUE = 0.35
RING_MIN_SATURATION = 0.55        # thin circle drawn around the disc
RING_MIN_VALUE = 0.45
MAGENTA_MIN_PIXELS = 60           # smallest magenta circle (in pixels) that counts

# Hue ranges in degrees: (color name, lowest hue, highest hue).
HUE_CLASSES = [
    ("red", 335, 360), ("red", 0, 25),
    ("yellow", 40, 75),
    ("green", 75, 165),
    ("magenta", 270, 335),
]

# Color -> label written in the CSV.
COLOR_TO_LABEL = {
    "red": "resistant",
    "green": "susceptible",
    "yellow": "intermediate",
    "magenta": "not read",   # confirmed by the project owner
}

# ---- Table result words (English and French) ------------------------------------
# Keys are lowercase letters only (accents and punctuation removed), because the
# text is normalized the same way before it is looked up.
RESULT_WORDS = {
    "susceptible": "susceptible",
    "resistant": "resistant",
    "intermediate": "intermediate",
    "nread": "not read",             # "N.read"
    # French screenshots
    "sensible": "susceptible",
    "intermediaire": "intermediate",
    "nonlu": "not read",             # "Non Lu"
}

# ---- Names that look like typos in the original CSV ----------------------------
# The screenshots show ETP for these, so discs read with these names are flagged
# for a person to check instead of being written.
TYPO_NAMES = {"EPT": "etp", "CTP": "etp"}

# ---- Decisions made by the project owner ---------------------------------------
# Applied to roi_labels_auto.csv only; the input file is never edited.
MANUAL_DIAMETER_FIXES = {
    "5_12_1__denoised-y3-x3": "6",   # the input file has "&"; the screenshot shows 6
}
