import cv2
from ultralytics import YOLO

# 加载自定义模型
model = YOLO("./runs/classify/best.pt", task='classify')

# 打开摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

while True:
    # 读取摄像头的每一帧
    ret, frame = cap.read()
    if not ret:
        print("无法读取帧")
        break

    # 使用模型进行预测
    # results = model.predict(frame)
    results = model.predict(frame, save=False)  # 使用 predict 方法
    # 获取预测结果
    confidence_threshold = 0.8  # 置信度阈值，可以根据实际情况调整

    for result in results:
        if result.probs is not None:
            class_probs = result.probs.data.cpu().numpy()
            top_class_idx = class_probs.argmax()
            top_class_name = result.names[top_class_idx]
            top_class_confidence = class_probs[top_class_idx]

            if top_class_confidence > confidence_threshold:
                label = f"{top_class_name} {top_class_confidence:.2f}"
            else:
                label = "Unknown"  # 低于阈值时显示 "Unknown"

            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 显示处理过的视频帧
    cv2.imshow("Real-Time YOLO Classification", frame)

    # 按下 'q' 键退出循环
    if cv2.waitKey(1) in [ord('q'), 27]:  # 按键盘上的q或esc退出（在英文输入法下）
        break

# 释放摄像头和关闭窗口
cap.release()
cv2.destroyAllWindows()
