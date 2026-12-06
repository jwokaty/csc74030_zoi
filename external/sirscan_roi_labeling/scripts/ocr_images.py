"""Step 1: run OCR on every SIRscan screenshot and save the raw result.

For each image `<name>.jpg` this writes `<cache_dir>/<name>.jpg.json`, a list of
[corner_points, text, confidence] entries exactly as returned by rapidocr.
Images that already have a cache file are skipped, so the script can be stopped
and started again.

Usage:
    python ocr_images.py IMAGE_DIR CACHE_DIR [--worker N --workers M]

With --worker and --workers, this process handles every M-th image only, so
several processes can share the work on a machine with several CPU cores.
"""
import argparse
import json
import os

from rapidocr_onnxruntime import RapidOCR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image_dir")
    parser.add_argument("cache_dir")
    parser.add_argument("--worker", type=int, default=0, help="number of this process, starting at 0")
    parser.add_argument("--workers", type=int, default=1, help="total number of processes")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    images = sorted(f for f in os.listdir(args.image_dir) if f.lower().endswith(".jpg"))
    my_images = images[args.worker::args.workers]

    ocr = RapidOCR()
    for number, name in enumerate(my_images, start=1):
        cache_path = os.path.join(args.cache_dir, name + ".json")
        if os.path.exists(cache_path):
            continue
        result, _ = ocr(os.path.join(args.image_dir, name))
        boxes = [[points, text, float(confidence)] for points, text, confidence in (result or [])]
        with open(cache_path, "w") as handle:
            json.dump(boxes, handle)
        print(f"{number}/{len(my_images)} {name}: {len(boxes)} text boxes", flush=True)


if __name__ == "__main__":
    main()
