"""Phase 2b: YOLO + RF-DETR consensus audit on the CURRENT dataset (after fixes).

Read-only: writes audit/phase2b/flags_consensus.csv and summary.json.

Each model's predictions are checked against the labels with the same rules as
audit_phase2.py (missing_label, wrong_class, loose_box, unconfirmed). Flags are
then merged per image:
  trust = "both"    both models raise the same flag on the same spot (IoU >= 0.5)
  trust = "yolo"    / "rfdetr": only one model raises it
For wrong_class "both" also requires the two models to suggest the same class.
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rfdetr import RFDETRBase
from ultralytics import YOLO

from audit_phase2 import NAMES, analyse, iou_matrix, load_gt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audit" / "phase2b"
YOLO_W = r"C:\Users\CV\Desktop\yolo_runs\civ_mil_uav_ft2\weights\best.pt"
RF_W = r"C:\Users\CV\Desktop\checkpoint_best_total.pth"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BATCH = 8


def suggested(note):
    return note.split("model says ")[-1] if "model says" in note else ""


def merge(fy, fr):
    """Merge two flag lists -> list of (issue, class, trust, conf_y, conf_r, box, note)."""
    out, used_r = [], set()
    for issue, cname, conf, box, note in fy:
        match = None
        for j, (i2, c2, conf2, box2, note2) in enumerate(fr):
            if j in used_r or i2 != issue:
                continue
            if iou_matrix(np.array([box]), np.array([box2]))[0, 0] < 0.5:
                continue
            if issue == "wrong_class" and suggested(note) != suggested(note2):
                continue
            match = j
            break
        if match is None:
            out.append((issue, cname, "yolo", conf, None, box, note))
        else:
            used_r.add(match)
            c2 = fr[match][1]
            cls = cname if cname == c2 else f"{cname}|{c2}"
            out.append((issue, cls, "both", conf, fr[match][2], box, note))
    for j, (issue, cname, conf, box, note) in enumerate(fr):
        if j not in used_r:
            out.append((issue, cname, "rfdetr", None, conf, box, note))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(YOLO_W)
    imgsz = yolo.overrides.get("imgsz", 640)
    rf = RFDETRBase(pretrain_weights=RF_W, num_classes=6)
    rows, t0 = [], time.time()
    for split in ["valid", "test", "train"]:
        files = sorted(p for p in (ROOT / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
        print(f"{split}: {len(files)} images", flush=True)
        for k in range(0, len(files), BATCH):
            batch = files[k:k + BATCH]
            ims = [Image.open(p).convert("RGB") for p in batch]
            ry = yolo.predict(ims, imgsz=imgsz, conf=0.1, iou=0.6, device=0, half=True, verbose=False)
            rr = rf.predict(ims, threshold=0.1)
            rr = rr if isinstance(rr, list) else [rr]
            for p, im, y, r in zip(batch, ims, ry, rr):
                w, h = im.size
                gt_b, gt_c = load_gt(ROOT / split / "labels" / (p.stem + ".txt"), w, h)
                fy = analyse(gt_b, gt_c, y.boxes.xyxy.cpu().numpy(),
                             y.boxes.cls.cpu().numpy().astype(int), y.boxes.conf.cpu().numpy())
                fr = analyse(gt_b, gt_c, np.asarray(r.xyxy, dtype=float).reshape(-1, 4),
                             np.asarray(r.class_id, dtype=int), np.asarray(r.confidence, dtype=float))
                for issue, cls, trust, cy, cr, box, note in merge(fy, fr):
                    rows.append([split, p.name, issue, cls, trust,
                                 "" if cy is None else round(float(cy), 3),
                                 "" if cr is None else round(float(cr), 3),
                                 *[round(float(v), 1) for v in box], note])
            done = min(k + BATCH, len(files))
            if done % 1000 < BATCH or done == len(files):
                print(f"  {split}: {done}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)

    with open(OUT / "flags_consensus.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "file", "issue", "class", "trust", "conf_yolo", "conf_rfdetr",
                     "x1", "y1", "x2", "y2", "note"])
        wr.writerows(rows)
    summ = {}
    for s in ["valid", "test", "train"]:
        c = Counter((r[2], r[4]) for r in rows if r[0] == s)
        summ[s] = {f"{i} [{t}]": n for (i, t), n in sorted(c.items())}
    summ["images_with_actionable_flags"] = {
        s: len({r[1] for r in rows if r[0] == s and r[2] != "unconfirmed"}) for s in ["valid", "test", "train"]}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    sys.exit(main())
