"""
CIFAR10图像分类项目 - 主程序入口

这是一个完整的PyTorch CIFAR10图像分类项目，包含以下功能：
1. 数据加载和数据增强
2. CNN模型定义
3. 训练循环（使用交叉熵损失和SGD优化器）
4. TensorBoard可视化
5. 模型保存和加载
6. 测试和推理功能

使用方法：
- 训练模型: python cifar10_main.py --mode train --epochs 10
- 测试模型: python cifar10_main.py --mode test
- 查看帮助: python cifar10_main.py --help
"""

import torch
import argparse
import os

from cifar10_dataset import get_cifar10_dataloaders
from cifar10_model import get_model
from cifar10_train import train_model
from cifar10_test import (
    load_model, 
    predict_single_image, 
    predict_from_test_set, 
    test_on_full_dataset
)


def main():
    """主函数"""
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='CIFAR10图像分类项目')
    
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'test', 'predict'],
                        help='运行模式: train(训练), test(测试), predict(单张预测)')
    
    parser.add_argument('--epochs', type=int, default=10,
                        help='训练轮数 (默认: 10)')
    
    parser.add_argument('--batch_size', type=int, default=128,
                        help='批次大小 (默认: 128)')
    
    parser.add_argument('--lr', type=float, default=0.01,
                        help='学习率 (默认: 0.01)')
    
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD动量 (默认: 0.9)')
    
    parser.add_argument('--data_dir', type=str, default='./dataset',
                        help='数据集目录 (默认: ./dataset)')
    
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='模型保存目录 (默认: ./checkpoints)')
    
    parser.add_argument('--log_dir', type=str, default='./runs',
                        help='TensorBoard日志目录 (默认: ./runs)')
    
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth',
                        help='模型检查点路径 (默认: ./checkpoints/best_model.pth)')
    
    parser.add_argument('--image_path', type=str, default=None,
                        help='要预测的图片路径 (仅在predict模式下使用)')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "="*60)
    print(f"CIFAR10图像分类项目")
    print("="*60)
    print(f"运行模式: {args.mode}")
    print(f"使用设备: {device}")
    print("="*60 + "\n")
    
    # CIFAR10类别
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 根据模式执行不同操作
    if args.mode == 'train':
        # ==================== 训练模式 ====================
        print("加载数据集...")
        train_loader, test_loader, _ = get_cifar10_dataloaders(
            batch_size=args.batch_size,
            data_dir=args.data_dir
        )
        
        print("\n创建模型...")
        model = get_model(num_classes=10, device=device)
        
        print("\n开始训练...")
        train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.lr,
            momentum=args.momentum,
            save_dir=args.save_dir,
            log_dir=args.log_dir
        )
        
        print("\n训练完成！")
        print(f"查看TensorBoard: tensorboard --logdir={args.log_dir}")
        
    elif args.mode == 'test':
        # ==================== 测试模式 ====================
        print("创建模型...")
        model = get_model(num_classes=10, device=device)
        
        print("\n加载模型权重...")
        if not os.path.exists(args.checkpoint):
            print(f"错误: 找不到模型文件 {args.checkpoint}")
            print("请先运行训练: python cifar10_main.py --mode train")
            return
        
        model, _ = load_model(model, args.checkpoint, device)
        
        print("\n加载测试数据...")
        _, test_loader, _ = get_cifar10_dataloaders(
            batch_size=100,
            data_dir=args.data_dir
        )
        
        # 在完整测试集上评估
        print("\n评估完整测试集...")
        test_on_full_dataset(model, test_loader, device, classes)
        
        # 可视化一些预测结果
        print("\n可视化预测结果...")
        predict_from_test_set(model, test_loader, classes, device, num_images=10)
        
    elif args.mode == 'predict':
        # ==================== 预测模式 ====================
        if args.image_path is None:
            print("错误: 预测模式需要指定 --image_path 参数")
            print("示例: python cifar10_main.py --mode predict --image_path ./test_image.png")
            return
        
        if not os.path.exists(args.image_path):
            print(f"错误: 找不到图片文件 {args.image_path}")
            return
        
        print("创建模型...")
        model = get_model(num_classes=10, device=device)
        
        print("\n加载模型权重...")
        if not os.path.exists(args.checkpoint):
            print(f"错误: 找不到模型文件 {args.checkpoint}")
            print("请先运行训练: python cifar10_main.py --mode train")
            return
        
        model, _ = load_model(model, args.checkpoint, device)
        
        # 预测单张图片
        print(f"\n预测图片: {args.image_path}")
        predict_single_image(
            model=model,
            image_path=args.image_path,
            classes=classes,
            device=device,
            show_image=True
        )


def quick_train():
    """
    快速训练函数（无命令行参数）
    适合在IDE或Jupyter中直接调用
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    # 加载数据
    print("加载数据集...")
    train_loader, test_loader, classes = get_cifar10_dataloaders(
        batch_size=128,
        data_dir='./dataset'
    )
    
    # 创建模型
    print("\n创建模型...")
    model = get_model(num_classes=10, device=device)
    
    # 训练模型
    print("\n开始训练...")
    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=10,
        learning_rate=0.01,
        momentum=0.9,
        save_dir='./checkpoints',
        log_dir='./runs'
    )
    
    print("\n训练完成！")
    print("查看TensorBoard: tensorboard --logdir=./runs")
    
    return model


def quick_test():
    """
    快速测试函数（无命令行参数）
    适合在IDE或Jupyter中直接调用
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    # CIFAR10类别
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 创建模型
    print("创建模型...")
    model = get_model(num_classes=10, device=device)
    
    # 加载权重
    checkpoint_path = './checkpoints/best_model.pth'
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到模型文件 {checkpoint_path}")
        print("请先运行 quick_train() 训练模型")
        return None
    
    print("\n加载模型权重...")
    model, _ = load_model(model, checkpoint_path, device)
    
    # 加载测试数据
    print("\n加载测试数据...")
    _, test_loader, _ = get_cifar10_dataloaders(
        batch_size=100,
        data_dir='./dataset'
    )
    
    # 评估模型
    print("\n评估模型...")
    test_on_full_dataset(model, test_loader, device, classes)
    
    # 可视化预测
    print("\n可视化预测结果...")
    predict_from_test_set(model, test_loader, classes, device, num_images=10)
    
    return model


if __name__ == '__main__':
    # 如果直接运行此文件，使用命令行参数
    main()
    
    # 也可以直接调用快速训练/测试函数：
    # model = quick_train()  # 快速训练
    # model = quick_test()   # 快速测试
