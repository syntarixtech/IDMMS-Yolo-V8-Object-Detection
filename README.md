# IDMMS YOLOv8 Object Detection

YOLOv8 detector for 6 classes: civilian vehicles, military aircraft, tanks, trucks, other military vehicles and soldiers.

## Classes

| ID | Class |
|---|---|
| 0 | civilian_vehicle |
| 1 | military_aircraft |
| 2 | military_tank |
| 3 | military_truck |
| 4 | military_vehicle |
| 5 | soldier |

## Repository layout

| Folder | Contents |
|---|---|
| `preprocessing/` | `clean_yolo_exact_duplicates.py`: removes duplicate images across train/val/test (prevents data leakage)<br>`merge_classes.py`: merges 20 aircraft types + 4 military classes into 5 military classes<br>`build_combined.py`: combines civilian, military and UAV soldier data into the final 6-class dataset, with Poisson-Gaussian noise augmentation on train |
| `dataset_cleaning/` | `audit_phase1.py`: checks label format, duplicates and train/val/test leakage<br>`audit_phase2b.py`: YOLO + RF-DETR consensus audit that flags wrong classes and missing boxes<br>`fix_step3_blocks.py`: fixes wrong class labels after visual review<br>`apply_missing_all.py`: adds the visually verified missing boxes |
| `training/` | `train.py` (YOLOv8s, 640 px, 25 epochs) and the Colab notebook `dataset_5class_train.ipynb` |
| `testing/` | `test.py`: evaluation on the test split |
| `results/` | Metrics and curves from the training run (`results.csv`, `args.yaml`, confusion matrices, PR curves) |
| `data.yaml` | Dataset config. Set `path` to your dataset folder. |

The dataset and model weights are not included in this repository.

## Setup

```
pip install -r requirements.txt
```

## Train

Edit `data` and `project` in `training/train.py`, then:

```
python training/train.py
```

## Test

Edit `WEIGHTS` in `testing/test.py`, then:

```
python testing/test.py
```

## Dataset format

YOLO format: one `.txt` per image, one line per box, `class x_center y_center width height`, normalized to 0-1.

```
dataset/
  train/images, train/labels
  valid/images, valid/labels
  test/images,  test/labels
```
