import torch
import torch.nn as nn

# 定义 Softmax 层，指定在第二个维度上应用
softmax = nn.Softmax(dim=1)
# 示例输入张量
input_tensor = torch.tensor([[2.0, 1.0, 0.1],
                             [1.0, 3.0, 0.2]])
# 应用 Softmax
output = softmax(input_tensor)
print(output)
