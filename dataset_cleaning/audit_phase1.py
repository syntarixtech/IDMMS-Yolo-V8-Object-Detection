"""Phase 1 dataset audit: label integrity, duplicates and split leakage.

Read-only: writes reports to ./audit/phase1/ and changes no dataset files.

Checks
  - label/image pairing: orphan labels, images with no label file, empty labels
  - label lines: wrong field count, bad class id, non-numeric, out-of-image
    coordinates, zero/tiny boxes
  - duplicate boxes in one image (same class, IoU > 0.9) and conflicting
    boxes (different class, IoU > 0.9: same object labeled twice)
  - exact duplicate images (MD5) within and across splits
  - near-duplicate images across splits (perceptual dHash): leakage
  - class / box-size statistics per split
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audit" / "phase1"
SPLITS = ["train", "valid", "test"]
NAMES = ["civilian_vehicle", "military_aircraft", "military_tank",
         "military_truck", "military_vehicle", "soldier"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TINY_PX = 3          # boxes narrower/shorter than this many pixels
DUP_IOU = 0.9
NEAR_DUP_BITS = 4    # dHash Hamming distance for near-duplicate


def hash_image(path):
    """Return (md5 of bytes, 64-bit dHash, width, height)."""
    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    with Image.open(path) as im:
        w, h = im.size
        g = im.convert("L").resize((9, 8), Image.BILINEAR)
        px = list(g.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return str(path), md5, bits, w, h


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    issues = []          # (split, file, line_no, issue, detail)
    stats = {}
    images = []          # (split, path)

    for split in SPLITS:
        img_dir, lbl_dir = ROOT / split / "images", ROOT / split / "labels"
        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.suffix == ".txt"}
        images += [(split, p) for p in imgs.values()]
        for stem in sorted(set(lbls) - set(imgs)):
            issues.append((split, lbls[stem].name, "", "orphan_label", "label file has no image"))
        for stem in sorted(set(imgs) - set(lbls)):
            issues.append((split, imgs[stem].name, "", "missing_label_file", "image has no label file"))
        stats[split] = {"images": len(imgs), "label_files": len(lbls),
                        "empty_label_files": 0, "boxes": Counter(),
                        "size": {n: Counter() for n in NAMES}}

    print(f"hashing {len(images)} images ...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        hashed = list(ex.map(hash_image, [str(p) for _, p in images], chunksize=32))
    info = {h[0]: h[1:] for h in hashed}  # path -> (md5, dhash, w, h)

    # ---- label line checks -------------------------------------------------
    for split, img_path in images:
        lbl = ROOT / split / "labels" / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        _, _, W, H = info[str(img_path)]
        lines = [ln for ln in lbl.read_text().splitlines()]
        if not any(ln.strip() for ln in lines):
            stats[split]["empty_label_files"] += 1
            continue
        boxes = []
        for i, ln in enumerate(lines, 1):
            parts = ln.split()
            if not parts:
                continue
            if len(parts) != 5:
                issues.append((split, lbl.name, i, "bad_field_count", ln.strip()[:80]))
                continue
            try:
                cls = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                issues.append((split, lbl.name, i, "non_numeric", ln.strip()[:80]))
                continue
            if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
                issues.append((split, lbl.name, i, "non_finite", ln.strip()))
                continue
            if not 0 <= cls < len(NAMES):
                issues.append((split, lbl.name, i, "bad_class_id", str(cls)))
                continue
            if bw <= 0 or bh <= 0:
                issues.append((split, lbl.name, i, "zero_size_box", ln.strip()))
                continue
            x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
            if x1 < -0.01 or y1 < -0.01 or x2 > 1.01 or y2 > 1.01:
                issues.append((split, lbl.name, i, "out_of_image",
                               f"{NAMES[cls]} x1={x1:.3f} y1={y1:.3f} x2={x2:.3f} y2={y2:.3f}"))
            pw, ph = bw * W, bh * H
            if pw < TINY_PX or ph < TINY_PX:
                issues.append((split, lbl.name, i, "tiny_box",
                               f"{NAMES[cls]} {pw:.1f}x{ph:.1f}px"))
            area = pw * ph
            size = "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
            stats[split]["boxes"][NAMES[cls]] += 1
            stats[split]["size"][NAMES[cls]][size] += 1
            boxes.append((i, cls, (x1, y1, x2, y2)))
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                ia, ca, ba = boxes[a]
                ib, cb, bb = boxes[b]
                v = iou(ba, bb)
                if v > DUP_IOU:
                    kind = "duplicate_box" if ca == cb else "conflicting_class_box"
                    issues.append((split, lbl.name, f"{ia}&{ib}", kind,
                                   f"{NAMES[ca]} vs {NAMES[cb]} IoU={v:.2f}"))

    # ---- duplicate images --------------------------------------------------
    by_md5 = defaultdict(list)
    for split, p in images:
        by_md5[info[str(p)][0]].append((split, p.name))
    exact_groups = [g for g in by_md5.values() if len(g) > 1]
    exact_cross = [g for g in exact_groups if len({s for s, _ in g}) > 1]

    # near-duplicates across splits: compare valid/test hashes to train hashes
    train_hashes = [(info[str(p)][1], p.name) for s, p in images if s == "train"]
    # 8 chunks of 8 bits: <=4 differing bits leaves at least 4 chunks identical
    buckets = defaultdict(list)
    for hsh, name in train_hashes:
        for k in range(8):
            buckets[(k, (hsh >> (8 * k)) & 0xFF)].append((hsh, name))
    near_cross = []
    for s, p in images:
        if s == "train":
            continue
        hsh = info[str(p)][1]
        seen = set()
        best = None
        for k in range(8):
            for th, tn in buckets.get((k, (hsh >> (8 * k)) & 0xFF), []):
                if tn in seen:
                    continue
                seen.add(tn)
                d = bin(hsh ^ th).count("1")
                if d <= NEAR_DUP_BITS and (best is None or d < best[0]):
                    best = (d, tn)
        if best:
            near_cross.append((s, p.name, best[1], best[0]))

    # ---- write reports -----------------------------------------------------
    with open(OUT / "label_issues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "line", "issue", "detail"])
        w.writerows(issues)
    with open(OUT / "exact_duplicate_images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "split", "file"])
        for gi, g in enumerate(exact_groups):
            for s, n in g:
                w.writerow([gi, s, n])
    with open(OUT / "cross_split_near_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "closest_train_file", "dhash_distance"])
        w.writerows(near_cross)

    summary = {
        "images": {s: stats[s]["images"] for s in SPLITS},
        "empty_label_files": {s: stats[s]["empty_label_files"] for s in SPLITS},
        "boxes_per_class": {s: dict(stats[s]["boxes"]) for s in SPLITS},
        "box_sizes": {s: {n: dict(c) for n, c in stats[s]["size"].items()} for s in SPLITS},
        "issue_counts": dict(Counter(i[3] for i in issues)),
        "issue_counts_by_split": {s: dict(Counter(i[3] for i in issues if i[0] == s)) for s in SPLITS},
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_extra_copies": sum(len(g) - 1 for g in exact_groups),
        "exact_duplicate_groups_across_splits": len(exact_cross),
        "near_duplicates_val_test_vs_train": dict(Counter(s for s, *_ in near_cross)),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
