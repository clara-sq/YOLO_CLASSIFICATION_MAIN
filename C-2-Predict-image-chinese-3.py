import os

import matplotlib
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import ImageFont, Image, ImageDraw
from matplotlib import pyplot as plt
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights


# 有 GPU 就用 GPU，没有就用 CPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print('device', device)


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

# 载入ImageNet 1000图像分类中文标签
df = pd.read_csv('imagenet_class_index.csv')
idx_to_labels = {}
for idx, row in df.iterrows():
    idx_to_labels[row['ID']] = [row['wordnet'], row['Chinese']]
# print(idx_to_labels)


img_path = 'test-images/banana1.jpg'
# img_path = 'test-images/husky1.jpeg'
# img_path = 'test-images/watermelon1.jpg'
# img_path = 'test-images/cat_dog.jpg'

img_pil = Image.open(img_path) # 用 pillow 载入
# img_pil.show()

# 执行图像分类预测
input_img = test_transform(img_pil).unsqueeze(0).to(device) # 预处理
pred_logits = model(input_img)   # 执行前向预测，得到所有类别的 logit 预测分数
pred_softmax = F.softmax(pred_logits, dim=1) # 对 logit 分数做 softmax 运算


# 各类别置信度柱状图
plt.figure(figsize=(8,4))

x = range(1000)
y = pred_softmax.cpu().detach().numpy()[0]

ax = plt.bar(x, y, alpha=0.5, width=0.3, color='yellow', edgecolor='red', lw=3)
plt.ylim([0, 1.0]) # y轴取值范围
# plt.bar_label(ax, fmt='%.2f', fontsize=15) # 置信度数值

plt.title(img_path, fontsize=30)
plt.xlabel('类别', fontsize=20)
plt.ylabel('置信度', fontsize=20)
plt.tick_params(labelsize=16) # 坐标文字大小

plt.show()

# 取置信度最大的 n 个结果
n = 5
top_n = torch.topk(pred_softmax, n)   # 取置信度最大的 n 个结果
pred_ids = top_n[1].cpu().detach().numpy().squeeze() # 解析出类别
pred_confs = top_n[0].cpu().detach().numpy().squeeze()    # 解析出置信度
print(pred_ids)
print((pred_confs))

# 图像分类结果写在原图上
# 使用指定的字体加载中文字体 (指定字体文件路径)
font = ImageFont.truetype("SimHei.ttf", 40)  # 例如，黑体（simhei.ttf），40号字体
text_color = (255, 0, 0)  # 红色文字
# 定义文字边框的颜色和偏移量（模拟边框）
border_color = (255, 255, 255)  # 白色边框
border_width = 3  # 边框宽度

draw = ImageDraw.Draw(img_pil)

for i in range(n):
    class_name = idx_to_labels[pred_ids[i]][1]  # 获取类别名称
    confidence = pred_confs[i] * 100  # 获取置信度
    text = '{:<12} {:>.4f}'.format(class_name, confidence)
    print(text)

    # 文字坐标
    text_position = (50, 100 + 50 * i)

    # 绘制边框（通过在八个方向分别绘制文字）
    for dx, dy in [(-border_width, 0), (border_width, 0), (0, -border_width), (0, border_width),
                   (-border_width, -border_width), (-border_width, border_width),
                   (border_width, -border_width), (border_width, border_width)]:
        draw.text((text_position[0] + dx, text_position[1] + dy), text, font=font, fill=border_color)

    # 绘制中心的红色文字
    draw.text(text_position, text, font=font, fill=text_color)

# 保存图像
img_pil.save('outputs/img-pred-chinese-C2-3.jpg')


