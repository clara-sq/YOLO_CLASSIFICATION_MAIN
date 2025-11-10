from ultralytics import YOLO

model = YOLO("yolov8s-cls.pt")

results = model.train(data='./datasets/garbage', epochs=10, batch=32, imgsz=640)