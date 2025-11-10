# 输入视频路径
import os
import shutil
import stat
import time

import cv2
import mmcv
import numpy as np
from PIL import Image
from mmengine import ProgressBar


# 图像预处理
# 测试集图像预处理-RCTN：缩放裁剪、转 Tensor、归一化
test_transform = transforms.Compose([transforms.Resize(256),
                                     transforms.CenterCrop(224),
                                     transforms.ToTensor(),
                                     transforms.Normalize(
                                         mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                                    ])


def pred_single_frame(img, n=5):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR 转 RGB
    img_pil = Image.fromarray(img_rgb)  # array 转 pil
    print(img_pil)
    input_img = test_transform(img_pil).unsqueeze(0).to(device)  # 预处理

    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)  # RGB转BGR

    return img_bgr

input_video = 'test-images/video_2.mp4'

# 读入待预测视频
imgs = mmcv.VideoReader(input_video)

prog_bar = ProgressBar(len(imgs))


# 创建临时文件夹，存放每帧结果
temp_out_dir = time.strftime('%Y%m%d%H%M%S')
os.mkdir(temp_out_dir)
print('创建文件夹 {} 用于存放每帧预测结果'.format(temp_out_dir))

# 对视频逐帧处理
for frame_id, img in enumerate(imgs):
    ## 处理单帧画面
    img = pred_single_frame(img, n=5)

    # 将处理后的该帧画面图像文件，保存至 /tmp 目录下
    cv2.imwrite(f'{temp_out_dir}/{frame_id:06d}.jpg', img)

    prog_bar.update()  # 更新进度条

def remove_readonly(func, path, excinfo):
    # 改变文件权限，确保文件可写
    os.chmod(path, stat.S_IWRITE)
    func(path)
shutil.rmtree(temp_out_dir, onerror=remove_readonly)
print('删除临时文件夹', temp_out_dir)