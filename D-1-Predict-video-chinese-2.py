import os
import shutil
import stat
import time

import cv2
import matplotlib
import mmcv
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import transforms
from mmengine import ProgressBar


# 有 GPU 就用 GPU，没有就用 CPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print('device:', device)

# 后端绘图，不显示，只保存
matplotlib.use('Agg')


# 载入预训练图像分类模型
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model = model.eval()
model = model.to(device)


# 图像预处理
# 测试集图像预处理-RCTN：缩放裁剪、转 Tensor、归一化
test_transform = transforms.Compose([transforms.Resize(256),
                                     transforms.CenterCrop(224),
                                     transforms.ToTensor(),
                                     transforms.Normalize(
                                         mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                                    ])
# 载入 ImageNet 1000 图像分类标签
df = pd.read_csv('imagenet_class_index.csv')
idx_to_labels = {}
for idx, row in df.iterrows():
    idx_to_labels[row['ID']] = [row['wordnet'], row['Chinese']]
# print(idx_to_labels)

# 使用指定的字体加载中文字体 (指定字体文件路径)
font = ImageFont.truetype("SimHei.ttf", 40)  # 例如，黑体（simhei.ttf），40号字体
# 定义文字边框的颜色和偏移量（模拟边框）
border_color = (255, 255, 255)  # 白色边框
border_width = 3  # 边框宽度

# 图像分类预测函数
def pred_single_frame(img, n=5):
    '''
    输入摄像头画面 bgr-array，输出前 n 个图像分类预测结果的图像 bgr-array
    '''
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR 转 RGB
    img_pil = Image.fromarray(img_rgb)  # array 转 pil
    input_img = test_transform(img_pil).unsqueeze(0).to(device)  # 预处理
    pred_logits = model(input_img)  # 执行前向预测，得到所有类别的 logit 预测分数
    pred_softmax = F.softmax(pred_logits, dim=1)  # 对 logit 分数做 softmax 运算

    top_n = torch.topk(pred_softmax, n)  # 取置信度最大的 n 个结果
    pred_ids = top_n[1].cpu().detach().numpy().squeeze()  # 解析出类别
    pred_confs = top_n[0].cpu().detach().numpy().squeeze()  # 解析出置信度
    # print(pred_ids)

    # 在图像上写字
    draw = ImageDraw.Draw(img_pil)
    # 在图像上写字
    for i in range(len(pred_confs)):
        pred_class = idx_to_labels[pred_ids[i]][1]
        text = '{:<15} {:>.3f}'.format(pred_class, pred_confs[i])
        text_position = (30, 60 + 40 * i)

        # 绘制边框（通过在八个方向分别绘制文字）
        for dx, dy in [(-border_width, 0), (border_width, 0), (0, -border_width), (0, border_width),
                       (-border_width, -border_width), (-border_width, border_width),
                       (border_width, -border_width), (border_width, border_width)]:
            draw.text((text_position[0] + dx, text_position[1] + dy), text, font=font, fill=border_color)

        # 文字坐标，中文字符串，字体，bgra颜色
        draw.text(text_position, text, font=font, fill=(255, 0, 0, 1))

    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)   # RGB转BGR

    return img_bgr, pred_softmax



# 创建临时文件夹，存放每帧结果
temp_out_dir = time.strftime('%Y%m%d%H%M%S')
os.mkdir(temp_out_dir)
print('创建文件夹 {} 用于存放每帧预测结果'.format(temp_out_dir))

# 读入待预测视频
input_video = 'test-images/video_2.mp4'  # 输入视频路径
imgs = mmcv.VideoReader(input_video)

prog_bar = ProgressBar(len(imgs))      # Progress Bar

# 对视频逐帧处理
for frame_id, img in enumerate(imgs):
    ## 处理单帧画面
    img, pred_softmax = pred_single_frame(img, n=5)

    # 将处理后的该帧画面图像文件，保存至 /tmp 目录下
    cv2.imwrite(f'{temp_out_dir}/{frame_id:06d}.jpg', img)

    prog_bar.update()  # 更新进度条

# 把每一帧串成视频文件
mmcv.frames2video(temp_out_dir, 'outputs/output-pred-video-chinese-2.mp4', fps=imgs.fps, fourcc='mp4v')

# 删除存放每帧画面的临时文件夹
def remove_readonly(func, path, excinfo):
    # 改变文件权限，确保文件可写
    os.chmod(path, stat.S_IWRITE)
    func(path)
shutil.rmtree(temp_out_dir, onerror=remove_readonly)
print('删除临时文件夹', temp_out_dir)