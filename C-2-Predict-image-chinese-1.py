import os

import matplotlib
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import ImageFont, Image, ImageDraw
from matplotlib import pyplot as plt, font_manager
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights


# 手动加载项目中本地的 SimHei.ttf 字体
font_path = './SimHei.ttf'  # 确保这里是项目中 SimHei.ttf 的相对路径
font = font_manager.FontProperties(fname=font_path)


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
# 载入一张测试图像
img_path = 'test-images/banana1.jpg'
# img_path = 'test-images/husky1.jpeg'
# img_path = 'test-images/watermelon1.jpg'
# img_path = 'test-images/cat_dog.jpg'

# 用 pillow 载入
img_pil = Image.open(img_path)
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
plt.xlabel('类别', fontsize=20, fontproperties=font)  # 中文"类别"
plt.ylabel('置信度', fontsize=20, fontproperties=font)  # 中文"置信度"
plt.tick_params(labelsize=16) # 坐标文字大小

# plt.show()


# 取置信度最大的 n 个结果
n = 5
top_n = torch.topk(pred_softmax, n)      # 取置信度最大的 n 个结果
pred_ids = top_n[1].cpu().detach().numpy().squeeze()   # 解析出类别
confs = top_n[0].cpu().detach().numpy().squeeze()      # 解析出置信度

# 载入ImageNet 1000图像分类中文标签
df = pd.read_csv('imagenet_class_index.csv')
idx_to_labels = {}
for idx, row in df.iterrows():
    idx_to_labels[row['ID']] = [row['wordnet'], row['Chinese']]
print(idx_to_labels)


# ------ 图像分类结果写在原图上 ------
# 使用指定的字体加载中文字体 (指定字体文件路径)
font = ImageFont.truetype("SimHei.ttf", 40)  # 例如，黑体（simhei.ttf），40号字体
# 创建 PIL 绘图对象
draw = ImageDraw.Draw(img_pil)

for i in range(n):
    class_name = idx_to_labels[pred_ids[i]][1]  # 获取类别名称
    confidence = confs[i]  * 100  # 获取置信度
    text = '{:<15} {:>.4f}'.format(class_name, confidence)
    print(text)

    # 绘制中文字符到图像上：文字坐标，中文字符串，字体，rgba颜色
    draw.text((25, 50 + 40 * i), text, font=font, fill=(255, 0, 0, 1))  # 颜色为红色，RGB格式

# 保存图像
img_pil.save('outputs/img-pred-chinese-C2-1.jpg')



