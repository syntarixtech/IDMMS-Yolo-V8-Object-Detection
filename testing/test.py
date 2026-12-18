"""Evaluate the trained YOLOv8 model on the test split.

Same as the command line:
  yolo detect val model=<best.pt> data=data.yaml split=test max_det=300 batch=8 device=0 workers=2
"""
from ultralytics import YOLO

WEIGHTS = r"C:\Users\CV\Desktop\yolo_runs\civ_mil_uav_ft2\weights\best.pt"  # change to your best.pt
DATA = "data.yaml"

model = YOLO(WEIGHTS)
metrics = model.val(data=DATA, split="test", max_det=300, batch=8, device=0, workers=2,
                    project="runs", name="test_results")
print(f"mAP50-95: {metrics.box.map:.4f}  mAP50: {metrics.box.map50:.4f}")
