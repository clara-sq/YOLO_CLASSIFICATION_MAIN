import cv2
import numpy as np
from PIL import Image

# 创建一个 BGR 格式的图像（500x500 像素），颜色为蓝色
# BGR 值为 (255, 0, 0)，表示蓝色
img_bgr = np.zeros((500, 500, 3), dtype=np.uint8)
img_bgr[:] = (255, 0, 0)  # 设置所有像素为蓝色

print(img_bgr)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # BGR转RGB
print(img_rgb)
img_pil = Image.fromarray(img_rgb)
img_pil.show()
print(img_pil)
# 显示 BGR 图像
# cv2.imshow('BGR Image', bgr_image)
# cv2.waitKey(0)  # 等待按键
# cv2.destroyAllWindows()  # 关闭窗口