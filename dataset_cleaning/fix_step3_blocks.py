"""Step 3: fix systematic class-swap blocks + apply visual wrong-class decisions.

  python fix_step3_blocks.py            apply (backs up all labels first)
  python fix_step3_blocks.py --undo     restore labels from the backup

Blocks (mil_ file number, all splits, incl. _pg / suffixed copies), verified by
visual samples in audit/self_review/blocks/:
  19950-20499  military_truck   -> military_tank      (60/60 sampled were tanks)
  19600-19949  military_truck  <-> military_vehicle   (truck labels = APC/MRAP, vehicle labels = trucks)
  15350-15399  military_truck   -> military_vehicle   (Humvees)
Decisions: audit/self_review/wrong_class/decisions.csv (KEEP/UNSURE/SPG untouched);
skipped for files inside the blocks above (block rule wins).
Log: audit/fixes/step3_changes.csv
"""
import csv
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "backups" / "labels_before_step3"
LOG = ROOT / "audit" / "fixes" / "step3_changes.csv"
NAMES = ["civilian_vehicle", "military_aircraft", "military_tank", "military_truck", "military_vehicle", "soldier"]
TANK, TRUCK, VEH = 2, 3, 4
BLOCKS = [((19950, 20499), {TRUCK: TANK}),
          ((19600, 19949), {TRUCK: VEH, VEH: TRUCK}),
          ((15350, 15399), {TRUCK: VEH})]
SPLITS = ("train", "valid", "test")


def block_of(stem):
    m = re.match(r"mil_(\d+)", stem)
    if not m:
        return None
    n = int(m.group(1))
    for (lo, hi), mp in BLOCKS:
        if lo <= n <= hi:
            return mp
    return None


def read_lines(p):
    return p.read_text().splitlines() if p.exists() else []


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def undo():
    n = 0
    for s in SPLITS:
        for p in (BACKUP / s).glob("*.txt"):
            shutil.copy2(p, ROOT / s / "labels" / p.name)
            n += 1
    print(f"restored {n} label files from {BACKUP}")


def main():
    if "--undo" in sys.argv:
        return undo()
    if BACKUP.exists():
        sys.exit(f"{BACKUP} exists: step 3 already applied? use --undo first or remove it.")
    for s in SPLITS:
        shutil.copytree(ROOT / s / "labels", BACKUP / s)
    log = []

    # 1) blocks
    for s in SPLITS:
        for p in sorted((ROOT / s / "labels").glob("mil_*.txt")):
            mp = block_of(p.stem)
            if not mp:
                continue
            out, changed = [], False
            for i, ln in enumerate(read_lines(p)):
                q = ln.split()
                if len(q) == 5 and int(q[0]) in mp:
                    new = mp[int(q[0])]
                    log.append([s, p.stem, i, NAMES[int(q[0])], NAMES[new], "block"])
                    q[0] = str(new)
                    ln, changed = " ".join(q), True
                out.append(ln)
            if changed:
                p.write_text("\n".join(out) + "\n")

    # 2) visual decisions
    from PIL import Image
    flags = list(csv.DictReader(open(ROOT / "audit/phase2b/flags_consensus.csv", encoding="utf-8")))
    idx = {r["tile"]: r for r in csv.DictReader(open(ROOT / "audit/self_review/wrong_class/index.csv", encoding="utf-8"))}
    skipped, missing = 0, 0
    for r in csv.DictReader(open(ROOT / "audit/self_review/wrong_class/decisions.csv")):
        dec = r["decision"]
        if dec in ("KEEP", "UNSURE", "SPG"):
            continue
        ix = idx[r["tile"]]
        fl = flags[int(ix["flag_row"])]
        assert fl["file"] == ix["file"] and fl["split"] == ix["split"], (r, fl)
        stem = Path(fl["file"]).stem
        if block_of(stem):
            skipped += 1
            continue
        lp = ROOT / fl["split"] / "labels" / (stem + ".txt")
        img = next((ROOT / fl["split"] / "images").glob(stem + ".*"))
        W, H = Image.open(img).size
        fb = [float(fl[k]) for k in ("x1", "y1", "x2", "y2")]
        lines = read_lines(lp)
        best, bi = 0.0, None
        for i, ln in enumerate(lines):
            q = ln.split()
            if len(q) != 5 or NAMES[int(q[0])] != fl["class"]:
                continue
            xc, yc, bw, bh = map(float, q[1:])
            gb = [(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H]
            v = iou(fb, gb)
            if v > best:
                best, bi = v, i
        if bi is None or best < 0.9:
            missing += 1
            print("no matching box:", r["tile"], fl["file"], fl["class"], round(best, 2))
            continue
        q = lines[bi].split()
        if dec == "DELETE":
            lines[bi] = None
            log.append([fl["split"], stem, bi, fl["class"], "DELETED", f"tile {r['tile']}"])
        else:
            q[0] = str(NAMES.index(dec))
            lines[bi] = " ".join(q)
            log.append([fl["split"], stem, bi, fl["class"], dec, f"tile {r['tile']}"])
        lp.write_text("\n".join(x for x in lines if x is not None) + "\n")

    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "line", "old", "new", "reason"])
        w.writerows(log)
    from collections import Counter
    print(Counter((r[5] if r[5] == "block" else "decision", r[3], r[4]) for r in log))
    print(f"decisions skipped (inside a block): {skipped}, unmatched: {missing}")
    for c in [(19950, 20499), (19600, 19949), (15350, 15399)]:
        pass
    for s in SPLITS:
        for c in ("*.cache",):
            for p in (ROOT / s).glob(c):
                p.unlink()


if __name__ == "__main__":
    main()
