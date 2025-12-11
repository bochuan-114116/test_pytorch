# CIFAR10 图像分类项目

这是一个完整的基于PyTorch的CIFAR10图像分类项目，包含数据加载、模型训练、测试和推理等完整功能。

## 项目结构

```
test_pytorch/
├── cifar10_dataset.py      # 数据加载模块（数据增强）
├── cifar10_model.py         # CNN模型定义
├── cifar10_train.py         # 训练模块（包含TensorBoard）
├── cifar10_test.py          # 测试和推理模块
├── cifar10_main.py          # 主程序入口
├── requirements.txt         # 依赖包列表
├── dataset/                 # 数据集目录
│   └── cifar-10-batches-py/ # CIFAR10数据
├── checkpoints/             # 模型保存目录（训练后生成）
│   ├── best_model.pth       # 最佳模型
│   └── final_model.pth      # 最终模型
└── runs/                    # TensorBoard日志（训练后生成）
```

## 功能特性

### 1. 数据加载 (`cifar10_dataset.py`)
- ✅ 加载CIFAR10数据集（10个类别，50000训练图片，10000测试图片）
- ✅ 数据增强：
  - 随机裁剪（RandomCrop with padding）
  - 随机水平翻转（RandomHorizontalFlip）
  - 归一化（使用CIFAR10统计值）
- ✅ DataLoader配置（批处理、多进程）

### 2. 模型定义 (`cifar10_model.py`)
- ✅ 简单CNN架构：
  - 3个卷积层（Conv2d + BatchNorm + ReLU + MaxPool）
  - 2个全连接层
  - Dropout防止过拟合
- ✅ 参数量统计
- ✅ 模型结构可视化

### 3. 训练功能 (`cifar10_train.py`)
- ✅ 训练循环（10个epoch）
- ✅ 损失函数：CrossEntropyLoss
- ✅ 优化器：SGD（带动量和权重衰减）
- ✅ 学习率调度：StepLR
- ✅ TensorBoard集成：
  - 记录训练/测试损失
  - 记录训练/测试准确率
  - 记录学习率变化
- ✅ 模型保存：
  - 自动保存最佳模型
  - 保存最终模型
  - 保存训练状态（可恢复训练）

### 4. 测试功能 (`cifar10_test.py`)
- ✅ 加载训练好的模型权重
- ✅ 完整测试集评估
- ✅ 各类别准确率统计
- ✅ 批次预测可视化
- ✅ 单张图片推理
- ✅ 预测结果可视化（图片+概率分布）

### 5. 主程序 (`cifar10_main.py`)
- ✅ 命令行接口
- ✅ 三种运行模式：train, test, predict
- ✅ 快速训练/测试函数（无需命令行）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 方法1：使用命令行

#### 训练模型
```bash
# 默认参数训练（10个epoch）
python cifar10_main.py --mode train

# 自定义参数训练
python cifar10_main.py --mode train --epochs 20 --batch_size 64 --lr 0.001
```

#### 测试模型
```bash
# 在完整测试集上评估
python cifar10_main.py --mode test

# 指定模型路径
python cifar10_main.py --mode test --checkpoint ./checkpoints/best_model.pth
```

#### 预测单张图片
```bash
python cifar10_main.py --mode predict --image_path ./test_image.png
```

### 方法2：在Python脚本或IDE中使用

```python
from cifar10_main import quick_train, quick_test

# 快速训练
model = quick_train()

# 快速测试
model = quick_test()
```

### 方法3：模块化使用

```python
import torch
from cifar10_dataset import get_cifar10_dataloaders
from cifar10_model import get_model
from cifar10_train import train_model
from cifar10_test import load_model, predict_single_image

# 1. 加载数据
train_loader, test_loader, classes = get_cifar10_dataloaders(batch_size=128)

# 2. 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = get_model(num_classes=10, device=device)

# 3. 训练
train_model(model, train_loader, test_loader, device, epochs=10)

# 4. 加载并预测
model, _ = load_model(model, './checkpoints/best_model.pth', device)
predict_single_image(model, 'test.png', classes, device)
```

## 查看训练过程（TensorBoard）

训练过程中的损失和准确率会自动记录到TensorBoard：

```bash
tensorboard --logdir=./runs
```

然后在浏览器中打开 `http://localhost:6006` 查看：
- 训练损失曲线
- 测试损失曲线
- 训练准确率曲线
- 测试准确率曲线
- 学习率变化

## 模型性能

使用默认参数训练10个epoch后，预期性能：
- **测试准确率**: ~75-80%
- **训练时间**: 约10-15分钟（使用GPU）
- **模型大小**: 约10MB

各类别准确率（参考）：
- airplane: 80-85%
- automobile: 85-90%
- bird: 70-75%
- cat: 65-70%
- deer: 75-80%
- dog: 70-75%
- frog: 80-85%
- horse: 80-85%
- ship: 85-90%
- truck: 80-85%

## CIFAR10数据集说明

- **类别数**: 10个
- **图片大小**: 32x32像素
- **通道数**: 3（RGB）
- **训练集**: 50,000张图片
- **测试集**: 10,000张图片

**类别列表**:
1. airplane（飞机）
2. automobile（汽车）
3. bird（鸟）
4. cat（猫）
5. deer（鹿）
6. dog（狗）
7. frog（青蛙）
8. horse（马）
9. ship（船）
10. truck（卡车）

## 命令行参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --mode | train | 运行模式: train/test/predict |
| --epochs | 10 | 训练轮数 |
| --batch_size | 128 | 批次大小 |
| --lr | 0.01 | 学习率 |
| --momentum | 0.9 | SGD动量 |
| --data_dir | ./dataset | 数据集目录 |
| --save_dir | ./checkpoints | 模型保存目录 |
| --log_dir | ./runs | TensorBoard日志目录 |
| --checkpoint | ./checkpoints/best_model.pth | 模型检查点路径 |
| --image_path | None | 要预测的图片路径（predict模式） |

## 技术栈

- **深度学习框架**: PyTorch
- **数据处理**: torchvision
- **可视化**: matplotlib, TensorBoard
- **图像处理**: PIL

## 代码特点

- ✅ **结构清晰**: 模块化设计，功能分离
- ✅ **注释详细**: 每个函数都有完整的文档字符串
- ✅ **易于扩展**: 可以轻松修改模型结构、超参数
- ✅ **最佳实践**: 使用BatchNorm、Dropout、学习率调度等技术
- ✅ **完整功能**: 从数据加载到模型部署的完整流程

## 常见问题

### Q: 训练太慢怎么办？
A: 
1. 确保使用GPU训练（检查 `torch.cuda.is_available()`）
2. 增大batch_size（如果显存允许）
3. 减少num_workers如果CPU较弱

### Q: 准确率不高怎么办？
A:
1. 增加训练轮数（--epochs 20或更多）
2. 尝试不同的学习率
3. 修改模型结构（增加层数或通道数）
4. 使用更复杂的数据增强

### Q: 显存不足怎么办？
A:
1. 减小batch_size
2. 减小模型通道数
3. 使用梯度累积技术

## 进一步优化建议

1. **模型改进**:
   - 使用ResNet或其他先进架构
   - 添加注意力机制
   - 使用预训练模型

2. **训练策略**:
   - 使用更复杂的学习率调度（CosineAnnealingLR）
   - 尝试其他优化器（Adam、AdamW）
   - 使用混合精度训练

3. **数据增强**:
   - 添加更多增强方法（Cutout、MixUp、AutoAugment）
   - 使用测试时增强（TTA）

4. **集成学习**:
   - 训练多个模型并集成
   - 使用不同的初始化和超参数

## 许可证

本项目仅供学习和研究使用。

## 作者

CIFAR10图像分类项目 - PyTorch实现
