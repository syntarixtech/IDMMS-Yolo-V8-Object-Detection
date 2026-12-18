import shutil
from pathlib import Path

# Change these two paths. SRC is your EXTRACTED dataset folder.
SRC = Path(r"C:/Users/CV/Desktop/Augmented Downsampled Dataset 001_Combined_24_Class_LeakageReduced_Review_Rebalanced_70_15_15")
DST = Path(r"C:/Users/CV/Desktop/dataset_5class")

NAMES = ["military_aircraft", "military_tank", "military_truck",
         "military_vehicle", "soldier"]

def new_id(old):
    if 0 <= old <= 19:      # all aircraft types
        return 0
    if 20 <= old <= 23:     # shift the rest: 20->1, 21->2, 22->3, 23->4
        return old - 19
    raise ValueError(f"unexpected class id {old}")

shutil.copytree(SRC, DST)   # original stays untouched

counts = [0] * len(NAMES)
for split in ("train", "val", "test"):
    files = [f for f in (DST / split / "labels").rglob("*.txt") if f.name != "classes.txt"]
    if not files:
        print(f"WARNING: no label files found in {split}/labels")
    for f in files:
        out = []
        for line in f.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls = new_id(int(float(parts[0])))
            counts[cls] += 1
            out.append(" ".join([str(cls)] + parts[1:]))
        f.write_text("".join(l + "\n" for l in out))
    print(split, len(files), "label files updated")

# Remove old caches so training re-reads the new labels
for cache in DST.rglob("*.cache"):
    cache.unlink()

yaml = [f"path: {DST.as_posix()}", "train: train/images", "val: val/images",
        "test: test/images", f"nc: {len(NAMES)}", "names:"]
yaml += [f"  {i}: {n}" for i, n in enumerate(NAMES)]
(DST / "dataset.yaml").write_text("\n".join(yaml) + "\n")

for name, c in zip(NAMES, counts):
    print(f"{name}: {c} boxes")
