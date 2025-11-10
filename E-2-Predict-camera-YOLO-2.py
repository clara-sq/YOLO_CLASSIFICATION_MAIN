import cv2
from ultralytics import YOLO

# 加载自定义模型
model = YOLO("./runs/classify/best.pt", task='classify')

# 打开摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

confidence_threshold = 0.2  # 将置信度阈值设为较低的值

while True:
    # 读取摄像头的每一帧
    ret, frame = cap.read()
    if not ret:
        print("无法读取帧")
        break

    # 使用模型进行预测
    results = model.predict(frame, save=False)  # 使用 predict 方法

    # 获取预测结果
    label_shown = False  # 标记是否显示了任何标签
    for result in results:
        if result.probs is not None:
            try:
                # 使用 `Probs` 对象的属性直接获取概率和分类信息
                top_5_indices = result.probs.top5  # 获取前五名的索引
                top_5_confidences = result.probs.top5conf  # 获取前五名的置信度

                for idx, (top_class_idx, top_class_confidence) in enumerate(zip(top_5_indices, top_5_confidences)):
                    top_class_name = result.names[top_class_idx]  # 获取对应的类别名称

                    # 检查置信度阈值
                    if top_class_confidence > confidence_threshold:
                        label = f"{top_class_name} {top_class_confidence:.2f}"
                    else:
                        label = "Unknown"

                    # 在帧上显示结果，依次向下排列，只显示前两个
                    if idx < 2:
                        position = (10, 30 + idx * 30)
                        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        label_shown = True

            except Exception as e:
                print(f"Error processing result: {e}")

    # 如果没有任何标签被显示，则显示 "Unknown"
    if not label_shown:
        cv2.putText(frame, "Unknown", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 显示处理过的视频帧
    cv2.imshow("Real-Time YOLO Classification", frame)

    # 按下 'q' 键退出循环
    if cv2.waitKey(1) in [ord('q'), 27]:  # 按键盘上的q或esc退出
        break

# 释放摄像头和关闭窗口
cap.release()
cv2.destroyAllWindows()
