import torch
from torch.nn import CrossEntropyLoss, L1Loss,MSELoss


# 1. 修正张量创建方式（用.to()指定数据类型）
inputs = torch.tensor([1, 2, 3]).to(torch.float32)
targets = torch.tensor([1, 2, 5]).to(torch.float32)

# 2. 修正形状调整的逻辑（基于自身张量操作）
inputs = torch.reshape(inputs, (1, 1, 1, 3))
targets = torch.reshape(targets, (1, 1, 1, 3))  # 改为基于targets自身

# 3. 计算L1损失
loss = L1Loss(reduction='sum')
result = loss(inputs, targets)

loss_mse=MSELoss()  
result_mse=loss_mse(inputs, targets)

x=torch.tensor([0.1,0.2,0.3])
y=torch.tensor([1])
x=torch.reshape(x,(1,3))
loss_cross=CrossEntropyLoss()
result_cross=loss_cross(x,y)

print(result_cross)

