from ultralytics import YOLO
import cv2
import os

# Load a model
model = YOLO("./runs/classify/best.pt", task='classify')  # load a custom model
# Predict with the model
results = model("./images", save=False)  # 不保存原始预测图像

# Iterate through each result
for result in results:
    # Access classification probabilities
    if result.probs is not None:
        # Move the tensor to CPU and then convert to NumPy
        class_probs = result.probs.data.cpu().numpy()  # 使用 data 属性
        print("Class Probabilities:", class_probs)

        # Get the top class and confidence
        top_class_idx = class_probs.argmax()  # 找到最大概率的索引
        top_class_name = result.names[top_class_idx]  # 获取对应的类别名称
        top_class_confidence = class_probs[top_class_idx]  # 获取最大概率

        print(f"Top Class: {top_class_name}, Confidence: {top_class_confidence:.2f}")

        # 手动读取原始图像路径
        original_image_path = result.path  # 假设这是原始图像路径
        image = cv2.imread(original_image_path)

        # 定义标签文字和颜色
        label = f"{top_class_name} {top_class_confidence:.2f}"
        position = (10, 30)  # 设置文本的位置
        color = (0, 255, 0)  # 绿色文本

        # 绘制自定义标签
        cv2.rectangle(image, (position[0] - 5, position[1] - 20), (position[0] + 200, position[1] + 10), (0, 0, 0), -1)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 保存修改后的图像
        new_image_path = os.path.join("./modified_images", os.path.basename(original_image_path))
        os.makedirs("./modified_images", exist_ok=True)
        cv2.imwrite(new_image_path, image)

    # Access original image shape
    print("Original Image Shape:", result.orig_shape)
