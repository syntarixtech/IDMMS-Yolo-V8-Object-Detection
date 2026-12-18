from ultralytics import YOLO

model = YOLO('yolov8s.pt')
model.train(
    data='/content/dataset_combined/data.yaml',
    epochs=25,
    imgsz=640,
    batch=16,
    device=0,
    fliplr=0.5,      # horizontal flip
    flipud=0.5,      # vertical flip
    scale=0.5,       # scaling
    hsv_h=0.015,     # colour jitter (YOLO defaults)
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    patience=15,
    optimizer='AdamW',
    project='/content/drive/MyDrive/yolo_runs',
    name='civ_mil_uav',
    exist_ok=True,
)