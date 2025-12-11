import torch
import torch.nn as nn
from torch.nn import MaxPool2d

# 使用简单的输入数据测试MaxPool
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10("test_pytorch/dataset", train=False, transform=torchvision.transforms.ToTensor(), download=False)
dataloader = DataLoader(dataset, batch_size=64)


#input=torch.tensor([[1,2,3,0,1],[0,1,2,3,1],[1,2,1,0,0],[5,2,3,1,1],[2,1,0,1,1]],dtype=torch.float32)
#input=torch.reshape(input,(-1,1,5,5))
#print(input.shape)
 
class Bobo(nn.Module):
    def __init__(self):
        super(Bobo,self).__init__()
        self.maxpool1=MaxPool2d(kernel_size=3,ceil_mode=False)

    def forward(self,input):
        output=self.maxpool1(input)
        return output


bobo=Bobo()

writer=SummaryWriter("../logs_maxpool")
step=0
for data in dataloader:
    imgs,targets=data
    writer.add_images("input",imgs,step)

    #output=torch.reshape(output,(-1,3,30,30))
    output=bobo(imgs)
    writer.add_images("output",output,step)
    step+=1
writer.close()
