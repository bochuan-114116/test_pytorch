from torch.utils.tensorboard import SummaryWriter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
# 如果数据集已下载，设置download=False；如果需要下载，请确保网络连接正常
dataset = torchvision.datasets.CIFAR10("test_pytorch/dataset", train=False, transform=torchvision.transforms.ToTensor(), download=False)
dataloader = DataLoader(dataset, batch_size=64)

class Bobo(nn.Module):
    def __init__(self):
        super(Bobo, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)
    
    def forward(self, x):
        x = self.conv1(x)
        return x

bobo = Bobo()

writer = SummaryWriter("../logs")
step=0
#torch.Size([64, 3, 32, 32])
#torch.Size([64, 6, 30, 30])
for data in dataloader:
    imgs,targets=data
    output=bobo(imgs)
    print(imgs.shape)
    print(output.shape)
    writer.add_images("input",imgs,step)

    output=torch.reshape(output,(-1,3,30,30))
    writer.add_images("output",output,step)
    step+=1
