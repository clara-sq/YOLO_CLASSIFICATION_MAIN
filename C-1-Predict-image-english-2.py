import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from matplotlib import pyplot as plt
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights


# 有 GPU 就用 GPU，没有就用 CPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# print('device', device)


# 载入预训练图像分类模型
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
model = model.eval()
model = model.to(device)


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
# img_path = 'test-images/basketball_shoe.jpeg'
# img_path = 'test-images/cat_dog.jpg'

# 用 pillow 载入
img_pil = Image.open(img_path)
# img_pil.show()
# print(np.array(img_pil).shape)


# ------ 执行图像分类预测 ------
input_img = test_transform(img_pil)  # 预处理
# print(input_img.shape)

input_img = input_img.unsqueeze(0).to(device)
# print(input_img.shape)

# 执行前向预测，得到所有类别的 logit 预测分数
pred_logits = model(input_img)
# print(pred_logits.shape)
# print(pred_logits)


pred_softmax = F.softmax(pred_logits, dim=1) # 对 logit 分数做 softmax 运算
# print(pred_softmax.shape)
# print(pred_softmax)

# ------ 预测结果分析 ------
# 各类别置信度柱状图
plt.figure(figsize=(8,4))

x = range(1000)
y = pred_softmax.cpu().detach().numpy()[0]
# print(pred_softmax.cpu().detach().numpy())
# print(y)


ax = plt.bar(x, y, alpha=0.5, width=0.3, color='yellow', edgecolor='red', lw=3)
plt.ylim([0, 1.0]) # y轴取值范围
# plt.bar_label(ax, fmt='%.2f', fontsize=15) # 置信度数值

plt.xlabel('Class', fontsize=20)
plt.ylabel('Confidence', fontsize=20)
plt.tick_params(labelsize=16) # 坐标文字大小
plt.title(img_path, fontsize=25)

# plt.show()


# 取置信度最大的 n 个结果
n = 5
top_n = torch.topk(pred_softmax, n)
print(top_n)

# 解析出类别
pred_ids = top_n[1].cpu().detach().numpy().squeeze()
print(pred_ids)

# 解析出置信度
pred_confs = top_n[0].cpu().detach().numpy().squeeze()
print(pred_confs)

# 载入ImageNet 1000图像分类标签
df = pd.read_csv('imagenet_class_index.csv')
# print(df["class"])

idx_to_labels = {}
for idx, row in df.iterrows():
    idx_to_labels[row['ID']] = [row['wordnet'], row['class']]
# print(idx_to_labels)

# 用 opencv 载入原图
img_bgr = cv2.imread(img_path)
for i in range(n):
    class_name = idx_to_labels[pred_ids[i]][1]  # 获取类别名称
    confidence = pred_confs[i] * 100            # 获取置信度
    text = '{:<18} {:>.4f}'.format(class_name, confidence)
    print(text)

    # !图片，添加的文字，左上角坐标，字体，字号，bgr颜色，线宽
    img_bgr = cv2.putText(img_bgr, text, (25, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255),7)
    img_bgr = cv2.putText(img_bgr, text, (25, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 3)

# 保存图像
cv2.imwrite('outputs/img-pred-english-C1-2.jpg', img_bgr)

