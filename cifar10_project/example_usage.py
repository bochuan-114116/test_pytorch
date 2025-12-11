"""
CIFAR10项目使用示例
演示如何使用项目的各个模块
"""

import torch
import matplotlib.pyplot as plt

# 导入项目模块
from cifar10_dataset import get_cifar10_dataloaders
from cifar10_model import get_model
from cifar10_train import train_model, evaluate_model
from cifar10_test import load_model, predict_from_test_set, test_on_full_dataset

# 配置matplotlib中文显示（可选）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def example_1_data_loading():
    """示例1：数据加载和可视化"""
    print("=" * 60)
    print("示例1：数据加载和可视化")
    print("=" * 60)
    
    # 加载数据
    train_loader, test_loader, classes = get_cifar10_dataloaders(
        batch_size=16,
        data_dir='./dataset'
    )
    
    # 获取一批数据
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    
    print(f"\n批次形状: {images.shape}")
    print(f"标签: {labels}")
    print(f"类别: {[classes[i] for i in labels[:8]]}")
    
    # 可视化前8张图片（需要反归一化）
    import numpy as np
    
    def denormalize(img):
        img = img.numpy().transpose((1, 2, 0))
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        return img
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        if i < 8:
            img = denormalize(images[i])
            ax.imshow(img)
            ax.set_title(f'{classes[labels[i]]}')
            ax.axis('off')
    plt.suptitle('CIFAR10训练数据示例')
    plt.tight_layout()
    plt.show()


def example_2_model_creation():
    """示例2：模型创建和结构查看"""
    print("\n" + "=" * 60)
    print("示例2：模型创建和结构查看")
    print("=" * 60)
    
    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 创建模型
    model = get_model(num_classes=10, device=device)
    
    # 测试前向传播
    test_input = torch.randn(4, 3, 32, 32).to(device)
    output = model(test_input)
    
    print(f"\n测试输入形状: {test_input.shape}")
    print(f"测试输出形状: {output.shape}")
    print(f"输出范围: [{output.min().item():.2f}, {output.max().item():.2f}]")


def example_3_quick_training():
    """示例3：快速训练（2个epoch演示）"""
    print("\n" + "=" * 60)
    print("示例3：快速训练演示（2个epoch）")
    print("=" * 60)
    
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    print("\n加载数据...")
    train_loader, test_loader, _ = get_cifar10_dataloaders(
        batch_size=128,
        data_dir='./dataset'
    )
    
    # 创建模型
    print("\n创建模型...")
    model = get_model(num_classes=10, device=device)
    
    # 训练（仅2个epoch用于演示）
    print("\n开始训练...")
    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=2,  # 仅训练2个epoch
        learning_rate=0.01,
        momentum=0.9,
        save_dir='./checkpoints_demo',
        log_dir='./runs_demo'
    )
    
    print("\n✓ 训练完成！")
    print("查看TensorBoard: tensorboard --logdir=./runs_demo")


def example_4_model_evaluation():
    """示例4：模型评估"""
    print("\n" + "=" * 60)
    print("示例4：模型评估")
    print("=" * 60)
    
    import os
    
    checkpoint_path = './checkpoints/best_model.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"\n未找到模型文件: {checkpoint_path}")
        print("请先运行训练: python cifar10_main.py --mode train")
        return
    
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 创建模型并加载权重
    print("\n加载模型...")
    model = get_model(num_classes=10, device=device)
    model, _ = load_model(model, checkpoint_path, device)
    
    # 加载测试数据
    print("\n加载测试数据...")
    _, test_loader, _ = get_cifar10_dataloaders(
        batch_size=100,
        data_dir='./dataset'
    )
    
    # 评估
    print("\n评估模型...")
    test_on_full_dataset(model, test_loader, device, classes)
    
    # 可视化预测
    print("\n可视化预测结果...")
    predict_from_test_set(model, test_loader, classes, device, num_images=10)


def example_5_single_prediction():
    """示例5：单张图片预测（从测试集提取一张图片）"""
    print("\n" + "=" * 60)
    print("示例5：单张图片预测")
    print("=" * 60)
    
    import os
    from PIL import Image
    import torchvision.transforms as transforms
    import numpy as np
    
    checkpoint_path = './checkpoints/best_model.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"\n未找到模型文件: {checkpoint_path}")
        print("请先运行训练: python cifar10_main.py --mode train")
        return
    
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 加载模型
    print("\n加载模型...")
    model = get_model(num_classes=10, device=device)
    model, _ = load_model(model, checkpoint_path, device)
    
    # 从测试集获取一张图片并保存
    print("\n从测试集获取一张图片...")
    _, test_loader, _ = get_cifar10_dataloaders(batch_size=1, data_dir='./dataset')
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    
    # 反归一化并保存图片
    def denormalize(img):
        img = img.cpu().numpy().transpose((1, 2, 0))
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        return img
    
    img_array = denormalize(images[0])
    img_pil = Image.fromarray((img_array * 255).astype(np.uint8))
    test_img_path = './test_image_demo.png'
    img_pil.save(test_img_path)
    
    print(f"真实标签: {classes[labels[0].item()]}")
    print(f"图片已保存到: {test_img_path}")
    
    # 使用模型预测
    from cifar10_test import predict_single_image
    
    print("\n进行预测...")
    predict_single_image(
        model=model,
        image_path=test_img_path,
        classes=classes,
        device=device,
        show_image=True
    )


def main():
    """主函数：运行所有示例"""
    print("\n" + "=" * 80)
    print(" " * 25 + "CIFAR10项目使用示例")
    print("=" * 80)
    
    while True:
        print("\n请选择要运行的示例:")
        print("1. 数据加载和可视化")
        print("2. 模型创建和结构查看")
        print("3. 快速训练演示（2个epoch）")
        print("4. 模型评估（需要已训练的模型）")
        print("5. 单张图片预测（需要已训练的模型）")
        print("6. 运行所有示例")
        print("0. 退出")
        
        choice = input("\n输入选项 (0-6): ").strip()
        
        if choice == '1':
            example_1_data_loading()
        elif choice == '2':
            example_2_model_creation()
        elif choice == '3':
            example_3_quick_training()
        elif choice == '4':
            example_4_model_evaluation()
        elif choice == '5':
            example_5_single_prediction()
        elif choice == '6':
            example_1_data_loading()
            example_2_model_creation()
            example_3_quick_training()
            example_4_model_evaluation()
            example_5_single_prediction()
        elif choice == '0':
            print("\n再见！")
            break
        else:
            print("\n无效选项，请重新输入。")
        
        input("\n按Enter键继续...")


if __name__ == '__main__':
    # 可以直接运行主函数（交互式菜单）
    main()
    
    # 或者直接调用单个示例函数：
    # example_1_data_loading()
    # example_2_model_creation()
    # example_3_quick_training()
    # example_4_model_evaluation()
    # example_5_single_prediction()
