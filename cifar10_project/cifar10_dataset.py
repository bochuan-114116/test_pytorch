"""
CIFAR10数据加载模块
包含数据集加载和数据增强功能
"""

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def get_cifar10_dataloaders(batch_size=64, data_dir='./dataset'):
    """
    加载CIFAR10数据集，并应用数据增强
    
    Args:
        batch_size: 批次大小，默认64
        data_dir: 数据集存储路径
    
    Returns:
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        classes: 类别名称列表
    """
    
    # 训练集数据增强：随机裁剪、水平翻转、归一化
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),  # 随机裁剪：先填充4像素，再裁剪到32x32
        transforms.RandomHorizontalFlip(),      # 随机水平翻转
        transforms.ToTensor(),                  # 转换为Tensor
        transforms.Normalize(                    # 归一化：使用CIFAR10的均值和标准差
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    # 测试集数据增强：仅归一化（不做随机变换）
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    # 加载训练集
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,  # 数据集已存在，不需要下载
        transform=train_transform
    )
    
    # 加载测试集
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=False,
        transform=test_transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,      # 训练集打乱顺序
        num_workers=2,     # 使用2个子进程加载数据
        pin_memory=True    # 加速数据传输到GPU
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,     # 测试集不打乱
        num_workers=2,
        pin_memory=True
    )
    
    # CIFAR10的10个类别
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"类别数量: {len(classes)}")
    
    return train_loader, test_loader, classes


if __name__ == '__main__':
    # 测试数据加载器
    train_loader, test_loader, classes = get_cifar10_dataloaders(batch_size=4)
    
    # 获取一个批次的数据
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    
    print(f"\n批次图像形状: {images.shape}")
    print(f"批次标签形状: {labels.shape}")
    print(f"标签内容: {labels}")
    print(f"对应类别: {[classes[label] for label in labels]}")
