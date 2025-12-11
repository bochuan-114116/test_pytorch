"""
CIFAR10测试和推理模块
包含模型加载和单张图片预测功能
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os


def load_model(model, checkpoint_path, device):
    """
    加载训练好的模型权重
    
    Args:
        model: 模型实例
        checkpoint_path: 权重文件路径
        device: 运行设备
    
    Returns:
        model: 加载权重后的模型
        checkpoint: 检查点信息字典
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"找不到模型文件: {checkpoint_path}")
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()  # 设置为评估模式
    
    print(f"成功加载模型: {checkpoint_path}")
    print(f"- Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"- 测试准确率: {checkpoint.get('test_acc', 'N/A'):.2f}%")
    print(f"- 测试损失: {checkpoint.get('test_loss', 'N/A'):.4f}")
    
    return model, checkpoint


def predict_single_image(model, image_path, classes, device, show_image=True):
    """
    对单张图片进行预测
    
    Args:
        model: 训练好的模型
        image_path: 图片路径
        classes: 类别名称列表
        device: 运行设备
        show_image: 是否显示图片
    
    Returns:
        predicted_class: 预测的类别名称
        confidence: 预测的置信度
        probabilities: 所有类别的概率分布
    """
    # 定义图片预处理（与训练时的测试集预处理一致）
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 确保图片大小为32x32
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    # 加载并预处理图片
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"无法打开图片 {image_path}: {e}")
    
    # 保存原始图片用于显示
    original_image = image.copy()
    
    # 转换图片
    input_tensor = transform(image)
    input_batch = input_tensor.unsqueeze(0)  # 添加batch维度: [1, 3, 32, 32]
    input_batch = input_batch.to(device)
    
    # 推理
    model.eval()
    with torch.no_grad():
        output = model(input_batch)
        probabilities = torch.softmax(output, dim=1)  # 转换为概率
        confidence, predicted_idx = torch.max(probabilities, 1)
    
    # 获取预测结果
    predicted_class = classes[predicted_idx.item()]
    confidence = confidence.item()
    probabilities = probabilities.cpu().numpy()[0]
    
    # 显示图片和预测结果
    if show_image:
        plt.figure(figsize=(10, 4))
        
        # 显示原始图片
        plt.subplot(1, 2, 1)
        plt.imshow(original_image)
        plt.title(f'预测: {predicted_class}\n置信度: {confidence*100:.2f}%', 
                  fontsize=12, fontweight='bold')
        plt.axis('off')
        
        # 显示概率分布
        plt.subplot(1, 2, 2)
        y_pos = np.arange(len(classes))
        plt.barh(y_pos, probabilities, align='center')
        plt.yticks(y_pos, classes)
        plt.xlabel('概率')
        plt.title('各类别预测概率分布')
        plt.xlim([0, 1])
        
        # 高亮预测类别
        max_idx = predicted_idx.item()
        plt.barh(max_idx, probabilities[max_idx], align='center', color='red')
        
        plt.tight_layout()
        plt.show()
    
    print(f"\n预测结果: {predicted_class}")
    print(f"置信度: {confidence*100:.2f}%")
    print("\n所有类别概率:")
    for i, cls in enumerate(classes):
        print(f"  {cls:12s}: {probabilities[i]*100:5.2f}%")
    
    return predicted_class, confidence, probabilities


def predict_from_test_set(model, test_loader, classes, device, num_images=10):
    """
    从测试集中随机选择图片进行预测，并可视化结果
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        classes: 类别名称列表
        device: 运行设备
        num_images: 要预测的图片数量
    """
    model.eval()
    
    # 获取一个批次的测试数据
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)
    
    # 推理
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
    
    # 反归一化用于显示
    def denormalize(img):
        img = img.cpu().numpy().transpose((1, 2, 0))
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        return img
    
    # 可视化前num_images张图片
    num_images = min(num_images, len(images))
    plt.figure(figsize=(15, 3))
    
    for idx in range(num_images):
        plt.subplot(2, 5, idx + 1)
        img = denormalize(images[idx])
        plt.imshow(img)
        
        true_label = classes[labels[idx]]
        pred_label = classes[predicted[idx]]
        
        # 正确预测用绿色，错误预测用红色
        color = 'green' if labels[idx] == predicted[idx] else 'red'
        plt.title(f'真实: {true_label}\n预测: {pred_label}', 
                  color=color, fontsize=9)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 统计准确率
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    accuracy = 100. * correct / total
    
    print(f"\n批次准确率: {accuracy:.2f}% ({correct}/{total})")


def test_on_full_dataset(model, test_loader, device, classes):
    """
    在完整测试集上评估模型性能
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 运行设备
        classes: 类别名称列表
    
    Returns:
        accuracy: 总体准确率
        class_accuracy: 各类别准确率字典
    """
    model.eval()
    
    correct = 0
    total = 0
    class_correct = [0] * len(classes)
    class_total = [0] * len(classes)
    
    print("正在测试完整数据集...")
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            # 总体统计
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 各类别统计
            c = (predicted == labels).squeeze()
            for i in range(labels.size(0)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    # 计算总体准确率
    accuracy = 100. * correct / total
    
    print("\n" + "="*60)
    print(f"测试集总体准确率: {accuracy:.2f}% ({correct}/{total})")
    print("="*60)
    
    # 计算各类别准确率
    print("\n各类别准确率:")
    class_accuracy = {}
    for i, cls in enumerate(classes):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
            class_accuracy[cls] = acc
            print(f"  {cls:12s}: {acc:5.2f}% ({class_correct[i]}/{class_total[i]})")
    
    return accuracy, class_accuracy


if __name__ == '__main__':
    from cifar10_dataset import get_cifar10_dataloaders
    from cifar10_model import get_model
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    # CIFAR10类别
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 创建模型
    model = get_model(num_classes=10, device=device)
    
    # 加载训练好的权重
    checkpoint_path = './checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        model, _ = load_model(model, checkpoint_path, device)
        
        # 加载测试数据
        _, test_loader, _ = get_cifar10_dataloaders(batch_size=100)
        
        # 在完整测试集上评估
        test_on_full_dataset(model, test_loader, device, classes)
        
        # 可视化一些预测结果
        predict_from_test_set(model, test_loader, classes, device, num_images=10)
    else:
        print(f"未找到模型文件: {checkpoint_path}")
        print("请先运行 cifar10_main.py 训练模型")
