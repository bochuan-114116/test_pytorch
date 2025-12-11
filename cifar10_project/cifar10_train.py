"""
CIFAR10训练模块
包含训练循环和TensorBoard日志记录功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import time
import os


def train_model(model, train_loader, test_loader, device, 
                epochs=10, learning_rate=0.01, momentum=0.9,
                save_dir='./checkpoints', log_dir='./runs'):
    """
    训练CIFAR10分类模型
    
    Args:
        model: 神经网络模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        device: 训练设备（cpu或cuda）
        epochs: 训练轮数
        learning_rate: 学习率
        momentum: SGD动量参数
        save_dir: 模型保存目录
        log_dir: TensorBoard日志目录
    
    Returns:
        model: 训练完成的模型
    """
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 初始化TensorBoard写入器
    writer = SummaryWriter(log_dir=log_dir)
    
    # 定义损失函数：交叉熵损失
    criterion = nn.CrossEntropyLoss()
    
    # 定义优化器：SGD（随机梯度下降）
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=5e-4  # L2正则化
    )
    
    # 学习率调度器：每30个epoch衰减一次
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30,
        gamma=0.1
    )
    
    print("\n" + "="*60)
    print(f"开始训练，共 {epochs} 个epoch")
    print(f"设备: {device}")
    print(f"学习率: {learning_rate}, 动量: {momentum}")
    print("="*60 + "\n")
    
    # 记录最佳准确率
    best_acc = 0.0
    
    # 训练循环
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # ==================== 训练阶段 ====================
        model.train()  # 设置为训练模式
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            # 将数据移到指定设备
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 梯度清零
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 参数更新
            optimizer.step()
            
            # 统计损失和准确率
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 每100个batch打印一次信息
            if (batch_idx + 1) % 100 == 0:
                avg_loss = running_loss / (batch_idx + 1)
                acc = 100. * correct / total
                print(f'Epoch [{epoch+1}/{epochs}] '
                      f'Batch [{batch_idx+1}/{len(train_loader)}] '
                      f'Loss: {avg_loss:.3f} | Acc: {acc:.2f}%')
        
        # 计算训练平均损失和准确率
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # ==================== 测试阶段 ====================
        test_loss, test_acc = evaluate_model(
            model, test_loader, criterion, device
        )
        
        # 学习率调度
        scheduler.step()
        
        # 记录到TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/test', test_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/test', test_acc, epoch)
        writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # 计算epoch耗时
        epoch_time = time.time() - epoch_start_time
        
        # 打印epoch总结
        print(f'\nEpoch [{epoch+1}/{epochs}] 完成 - 耗时: {epoch_time:.1f}s')
        print(f'训练 - Loss: {train_loss:.3f} | Acc: {train_acc:.2f}%')
        print(f'测试 - Loss: {test_loss:.3f} | Acc: {test_acc:.2f}%')
        print('-' * 60 + '\n')
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
            }, save_path)
            print(f'✓ 保存最佳模型 (准确率: {best_acc:.2f}%) 到: {save_path}\n')
    
    # 保存最终模型
    final_save_path = os.path.join(save_dir, 'final_model.pth')
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_acc': test_acc,
        'test_loss': test_loss,
    }, final_save_path)
    
    print("="*60)
    print(f"训练完成！")
    print(f"最佳测试准确率: {best_acc:.2f}%")
    print(f"最终模型保存到: {final_save_path}")
    print("="*60)
    
    # 关闭TensorBoard写入器
    writer.close()
    
    return model


def evaluate_model(model, data_loader, criterion, device):
    """
    评估模型在数据集上的性能
    
    Args:
        model: 神经网络模型
        data_loader: 数据加载器
        criterion: 损失函数
        device: 运行设备
    
    Returns:
        avg_loss: 平均损失
        accuracy: 准确率（百分比）
    """
    model.eval()  # 设置为评估模式
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():  # 不计算梯度，节省内存
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = running_loss / len(data_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


if __name__ == '__main__':
    # 测试训练函数
    from cifar10_dataset import get_cifar10_dataloaders
    from cifar10_model import get_model
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    train_loader, test_loader, _ = get_cifar10_dataloaders(batch_size=128)
    
    # 创建模型
    model = get_model(num_classes=10, device=device)
    
    # 训练模型（仅训练2个epoch用于测试）
    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=2,
        learning_rate=0.01,
        momentum=0.9
    )
