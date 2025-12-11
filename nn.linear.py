import torchvision
import torch
from torch import nn
from torch.nn import Linear
from torch.utils.data import DataLoader


dataset=torchvision.datasets.CIFAR10('test_pytorch/dataset',train=False,download = False,transform=torchvision.transforms.ToTensor())
dataloader=DataLoader(dataset,batch_size=64)


class Bobo(nn.Module):
    def __init__(self):
        super(Bobo,self).__init__()
        self.linear1=Linear(196608,10)
    
    def forward(self,input):
        output=self.linear1(input)
        return output

bobo=Bobo()

for data in dataloader:
    imgs,targets=data
    #output=torch.reshape(imgs,(1,1,1,-1))

    output=torch.flatten(imgs)
    print(imgs.shape)
    print(output.shape)
    output=bobo(output)
    
