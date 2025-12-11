import torchvision
import torch
from torch import nn
from torch.nn.modules import padding
from torchvision import transforms
from torch.nn import Linear,Conv2d,MaxPool2d,Flatten, Sequential,CrossEntropyLoss
from torch.utils.tensorboard import SummaryWriter  
from torch.utils.data import DataLoader


dataset=torchvision.datasets.CIFAR10('test_pytorch/dataset',train=False,download = False,transform=torchvision.transforms.ToTensor())
dataloader=DataLoader(dataset,batch_size=64,drop_last=True)

class Bobo(nn.Module):
    def __init__(self):
        super(Bobo,self).__init__()
        """
        self.conv1=Conv2d(3,32,5,padding=2)
        self.maxpool1=MaxPool2d(2)
        self.conv2=Conv2d(32,32,5,padding=2)
        self.maxpool2=MaxPool2d(2)
        self.conv3=Conv2d(32,64,5,padding=2)
        self.maxpoo3=MaxPool2d(2)
        self.flatten=Flatten()
        self.linear1=Linear(1024,64)
        self.linear2=Linear(64,10)
        """
        self.model1=Sequential(
            Conv2d(3,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,64,5,padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024,64),
            Linear(64,10)
        )

    def forward(self,x):
        """
        x=self.conv1(x)
        x=self.maxpool1(x)
        x=self.conv2(x)
        x=self.maxpool2(x)
        x=self.conv3(x)
        x=self.maxpoo3(x)
        x=self.flatten(x)
        x=self.linear1(x)
        x=self.linear2(x)
        """
        x = self.model1(x)
        return x

loss=CrossEntropyLoss()

bobo=Bobo()

optim = torch.optim.SGD(bobo.parameters(),lr=0.01)
for  epoch in range(20):
    running_loss=0.0
    for data in dataloader:
        imgs,targets=data
        outputs=bobo(imgs)
    #print(outputs)
    #print(targets)
        result_loss=loss(outputs,targets)
        optim.zero_grad()
        result_loss.backward()
        optim.step()
        running_loss+=result_loss
    print(result_loss)


