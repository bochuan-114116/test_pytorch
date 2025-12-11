"""
CIFAR10数据集下载脚本
如果自动下载失败，可以手动下载后放到指定目录
"""
import torchvision
import os

def download_cifar10():
    """下载CIFAR10数据集"""
    print("=" * 60)
    print("CIFAR10数据集下载")
    print("=" * 60)
    
    data_dir = "../data"
    
    # 创建数据目录
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"✓ 创建数据目录: {data_dir}")
    
    try:
        print("\n正在下载CIFAR10数据集...")
        print("如果下载失败，可以手动下载:")
        print("下载地址: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz")
        print(f"解压到: {os.path.abspath(data_dir)}/cifar-10-batches-py/")
        print("\n" + "-" * 60)
        
        # 尝试下载训练集
        print("\n1. 下载训练集...")
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=torchvision.transforms.ToTensor()
        )
        print(f"✓ 训练集下载成功! 样本数: {len(train_dataset)}")
        
        # 尝试下载测试集
        print("\n2. 下载测试集...")
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=torchvision.transforms.ToTensor()
        )
        print(f"✓ 测试集下载成功! 样本数: {len(test_dataset)}")
        
        print("\n" + "=" * 60)
        print("数据集下载完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 下载失败: {str(e)}")
        print("\n手动下载步骤:")
        print("1. 访问: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz")
        print("2. 下载文件并解压")
        print(f"3. 将解压后的 'cifar-10-batches-py' 文件夹放到: {os.path.abspath(data_dir)}/")
        print("\n或者使用镜像下载:")
        print("1. 清华镜像: https://mirrors.tuna.tsinghua.edu.cn/")
        print("2. 搜索 CIFAR-10 数据集")

if __name__ == "__main__":
    download_cifar10()
    input("\n按回车键退出...")
