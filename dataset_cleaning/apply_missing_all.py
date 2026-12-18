"""Add the visually verified missing boxes from audit/self_review/missing_all/decisions.csv to the corrected copy.
Codes: C/A/T/R/V/S = add with class 0..5; N = not an object; U = unsure (left out, listed for manual review).
Box = YOLO+RF-DETR consensus box (as drawn on the sheets), clipped to the image.
A box is skipped if it overlaps (IoU >= 0.5) a label already in the file or a box added earlier in this run.
--undo restores the backed-up label files."""
import csv
import shutil
import sys
from pathlib import Path

from PIL import Image

SRC = Path(__file__).resolve().parent
DST = SRC.parent / "dataset_combined_corrected"
REV = SRC / "audit" / "self_review" / "missing_all"
BK = SRC / "backups" / "corrected_before_missing_all"
LOG = SRC / "audit" / "fixes" / "missing_all_added.csv"
SKIP = SRC / "audit" / "fixes" / "missing_all_not_added.csv"
NAMES = ["civilian_vehicle", "military_aircraft", "military_tank", "military_truck", "military_vehicle", "soldier"]
CODE = {"C": 0, "A": 1, "T": 2, "R": 3, "V": 4, "S": 5}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def boxes(lp, W, H):
    out = []
    if lp.exists():
        for ln in lp.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                _, cx, cy, w, h = map(float, p)
                out.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def main():
    if "--undo" in sys.argv:
        for p in BK.rglob("*.txt"):
            shutil.copy2(p, DST / p.relative_to(BK))
        for p in (BK / "_new_files.txt").read_text().split() if (BK / "_new_files.txt").exists() else []:
            (DST / p).unlink(missing_ok=True)
        print("restored"); return
    assert not BK.exists(), "already applied"
    BK.mkdir(parents=True)
    idx = {r["tile"]: r for r in csv.DictReader(open(REV / "index.csv"))}
    log, skipped, new_files = [], [], []
    for d in csv.DictReader(open(REV / "decisions.csv")):
        r = idx[d["tile"]]
        s, stem = r["split"], r["file"]
        if d["code"] not in CODE:
            skipped.append([d["tile"], s, stem, r["class"], d["code"], "unsure - manual review" if d["code"] == "U" else "not an object (visual check)"])
            continue
        lp = DST / s / "labels" / f"{stem}.txt"
        W, H = Image.open(next((DST / s / "images").glob(stem + ".*"))).size
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if any(iou((x1, y1, x2, y2), b) >= 0.5 for b in boxes(lp, W, H)):
            skipped.append([d["tile"], s, stem, r["class"], d["code"], "overlaps an existing/added box (IoU>=0.5)"])
            continue
        c = CODE[d["code"]]
        line = f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
        b = BK / s / "labels" / lp.name
        if not b.exists():
            if lp.exists():
                b.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(lp, b)
            elif f"{s}/labels/{lp.name}" not in new_files:
                new_files.append(f"{s}/labels/{lp.name}")
        txt = lp.read_text() if lp.exists() else ""
        if txt and not txt.endswith("\n"):
            txt += "\n"
        lp.write_text(txt + line + "\n")
        note = "" if NAMES[c] == r["class"].split("|")[0] else f" (models said {r['class']})"
        log.append([s, stem, c, NAMES[c], round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), r["conf_yolo"], r["conf_rfdetr"],
                    f"missing-label tile {d['tile']}: YOLO+RF-DETR agree, visually verified{note}"])
    (BK / "_new_files.txt").write_text("\n".join(new_files))
    with open(LOG, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "file", "class_id", "class_name", "x1", "y1", "x2", "y2", "conf_yolo", "conf_rfdetr", "reason"]); w.writerows(log)
    with open(SKIP, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["tile", "split", "file", "model_class", "code", "reason"]); w.writerows(skipped)
    print("added", len(log), "| not added", len(skipped), "| new label files", len(new_files))


if __name__ == "__main__":
    main()
