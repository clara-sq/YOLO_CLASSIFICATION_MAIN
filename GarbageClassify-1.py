from ultralytics import YOLO
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()

    model = YOLO("yolov8s-cls.pt")

    results = model.train(data='./datasets/leafs', epochs=50, batch=32, imgsz=320)


