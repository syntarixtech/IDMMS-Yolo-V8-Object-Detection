"""
Build one combined YOLO dataset from:
  - RoadVehicles_v2   (civilian_vehicle)
  - dataset_5class    (military_aircraft, tank, truck, military_vehicle, soldier)
  - UAV_MAI           (soldier only; all other UAV classes are dropped)

Steps per image:
  1. Copy the image and remap its label class IDs into one shared list.
  2. Prefix file names (civ_ / mil_) so the two datasets cannot overwrite each other.
  3. For TRAIN images only, add a Poisson-Gaussian noisy copy:
       x  = pixel / 255            (normalize to 0.0-1.0)
       y  = Poisson(x * LAMBDA) / LAMBDA + Normal(0, SIGMA)
       y  = clip(y, 0, 1)          (back to 8-bit so YOLO can read it)
  Valid and test images are never noised.

Run:  python build_combined.py
Delete C:\\Users\\CV\\Desktop\\dataset_combined before re-running.
Needs: opencv-python, numpy, pyyaml (all installed with ultralytics).
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

CIV_DIR = Path(r"C:\Users\CV\Desktop\RoadVehicles_v2")
MIL_DIR = Path(r"C:\Users\CV\Desktop\dataset_5class")
UAV_DIR = Path(r"C:\Users\CV\Desktop\UAV_MAI")
OUT_DIR = Path(r"C:\Users\CV\Desktop\dataset_combined")

NOISY_TRAIN_COPIES = True   # one extra noisy copy per train image
PHOTON_LAMBDA = 30.0        # Poisson "photon" scale: lower = more shot noise
READ_SIGMA = 0.02           # Gaussian read-noise std on the 0-1 scale
SEED = 42

SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
rng = np.random.default_rng(SEED)


def load_names(d: Path):
    cfg_path = d / "dataset.yaml" if (d / "dataset.yaml").exists() else d / "data.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


civ_names = load_names(CIV_DIR)
mil_names = load_names(MIL_DIR)
uav_names = load_names(UAV_DIR)

# Build one shared class list. Identical names across datasets share an ID.
combined = []


def add_name(name):
    if name not in combined:
        combined.append(name)
    return combined.index(name)


civ_map = {i: add_name(n) for i, n in enumerate(civ_names)}
mil_map = {i: add_name(n) for i, n in enumerate(mil_names)}
# UAV: keep only 'soldier'. Any other class is left out of the map, so remap_label drops it.
uav_map = {i: add_name(n) for i, n in enumerate(uav_names) if n == "soldier"}

print("Civilian classes:", civ_names, "->", civ_map)
print("Military classes:", mil_names, "->", mil_map)
print("UAV classes:", uav_names, "->", uav_map)
print("Combined classes:", combined)


def poisson_gaussian(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0                       # 0.0-1.0
    noisy = rng.poisson(x * PHOTON_LAMBDA).astype(np.float32) / PHOTON_LAMBDA
    noisy += rng.normal(0.0, READ_SIGMA, x.shape).astype(np.float32)
    noisy = np.clip(noisy, 0.0, 1.0)
    return np.round(noisy * 255.0).astype(np.uint8)


def remap_label(label_file: Path, mapping: dict) -> str:
    if not label_file.exists():
        return ""
    out = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 or len(parts) % 2 == 0:
            continue
        cls = int(float(parts[0]))
        if cls not in mapping:
            continue
        if len(parts) == 5:
            coords = parts[1:]   # normal bounding box: x y w h
        else:
            # Polygon label (class x1 y1 x2 y2 ...): convert to a bounding box
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            coords = [f"{(x0 + x1) / 2:.6f}", f"{(y0 + y1) / 2:.6f}",
                      f"{x1 - x0:.6f}", f"{y1 - y0:.6f}"]
        out.append(" ".join([str(mapping[cls])] + coords))
    return "\n".join(out) + ("\n" if out else "")


def write_pair(split: str, stem: str, img: np.ndarray | None, src_img: Path | None, label_text: str, ext: str):
    img_out = OUT_DIR / split / "images" / f"{stem}{ext}"
    lbl_out = OUT_DIR / split / "labels" / f"{stem}.txt"
    if src_img is not None:
        shutil.copy2(src_img, img_out)
    else:
        cv2.imwrite(str(img_out), img)
    lbl_out.write_text(label_text, encoding="utf-8")


counts = {s: 0 for s in SPLITS}
noisy_counts = 0
skipped_uav = 0
box_counts = {n: 0 for n in combined}

for split in SPLITS:
    (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    for tag, src, mapping in [("civ", CIV_DIR, civ_map), ("mil", MIL_DIR, mil_map), ("uav", UAV_DIR, uav_map)]:
        split_name = split
        if split == "valid" and not (src / "valid" / "images").exists() and (src / "val" / "images").exists():
            split_name = "val"   # some exports name the validation folder "val"
        img_dir = src / split_name / "images"
        lbl_dir = src / split_name / "labels"
        if not img_dir.exists():
            print(f"WARNING: missing {img_dir}")
            continue

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            new_stem = f"{tag}_{img_path.stem}"
            ext = img_path.suffix.lower()
            label_text = remap_label(lbl_dir / f"{img_path.stem}.txt", mapping)

            # UAV: drop any image that has no soldier box after filtering.
            if tag == "uav" and not label_text.strip():
                skipped_uav += 1
                continue

            # Original image: copied unchanged (8-bit). YOLO scales it to 0-1 on load.
            write_pair(split, new_stem, None, img_path, label_text, ext)
            counts[split] += 1

            for line in label_text.splitlines():
                box_counts[combined[int(line.split()[0])]] += 1

            # Train only: Poisson-Gaussian noisy copy. Saved as PNG (lossless).
            if split == "train" and NOISY_TRAIN_COPIES:
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    print(f"WARNING: unreadable {img_path}")
                    continue
                noisy = poisson_gaussian(img)
                write_pair(split, f"{new_stem}_pg", noisy, None, label_text, ".png")
                noisy_counts += 1

# Write the YOLO config.
yaml_text = (
    f"path: {OUT_DIR}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    f"nc: {len(combined)}\n"
    f"names: {json.dumps(combined)}\n"
)
(OUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

print("\nImages per split (originals):", counts)
print("Noisy train copies added:", noisy_counts)
print("UAV images removed (no soldier box):", skipped_uav)
print("Boxes per class:")
for name in combined:
    print(f"  {name}: {box_counts[name]}")
print(f"\nDone. Config: {OUT_DIR / 'data.yaml'}")
