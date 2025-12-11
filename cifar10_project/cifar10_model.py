"""
CIFAR10分类CNN模型定义
包含3个卷积层和2个全连接层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CIFAR10CNN(nn.Module):
    """
    简单的CNN模型用于CIFAR10图像分类
    
    结构：
    - 3个卷积层（带BatchNorm和MaxPooling）
    - 2个全连接层
    - 激活函数：ReLU
    """
    
    def __init__(self, num_classes=10):
        super(CIFAR10CNN, self).__init__()
        
        # 第一个卷积块：输入3通道(RGB) -> 输出32通道
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(32)  # 批归一化，加速训练
        
        # 第二个卷积块：32通道 -> 64通道
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)
        
        # 第三个卷积块：64通道 -> 128通道
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)
        
        # 最大池化层：2x2窗口，步长2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dropout层，防止过拟合
        self.dropout = nn.Dropout(0.5)
        
        # 全连接层1：128*4*4 -> 256
        # 经过3次池化后，32x32 -> 16x16 -> 8x8 -> 4x4
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        
        # 全连接层2：256 -> 10（类别数）
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入图像张量 [batch_size, 3, 32, 32]
        
        Returns:
            输出logits [batch_size, num_classes]
        """
        # 卷积块1 + ReLU + 池化: [B, 3, 32, 32] -> [B, 32, 16, 16]
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # 卷积块2 + ReLU + 池化: [B, 32, 16, 16] -> [B, 64, 8, 8]
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # 卷积块3 + ReLU + 池化: [B, 64, 8, 8] -> [B, 128, 4, 4]
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # 展平: [B, 128, 4, 4] -> [B, 2048]
        x = x.view(x.size(0), -1)
        
        # 全连接层1 + ReLU + Dropout
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # 全连接层2（输出层）
        x = self.fc2(x)
        
        return x


def get_model(num_classes=10, device='cpu'):
    """
    创建并返回模型实例
    
    Args:
        num_classes: 类别数量
        device: 运行设备（cpu或cuda）
    
    Returns:
        model: 模型实例
    """
    model = CIFAR10CNN(num_classes=num_classes)
    model = model.to(device)
    
    # 打印模型结构
    print("=" * 60)
    print("模型结构:")
    print("=" * 60)
    print(model)
    print("=" * 60)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print("=" * 60)
    
    return model


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    model = get_model(num_classes=10, device=device)
    
    # 测试前向传播
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 32, 32).to(device)
    output = model(test_input)
    
    print(f"\n测试输入形状: {test_input.shape}")
    print(f"测试输出形状: {output.shape}")
    print(f"输出示例:\n{output}")
