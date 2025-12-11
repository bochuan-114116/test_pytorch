from prompt_toolkit import output
import torch
from torch import nn
from torch.nn import ReLU, Sigmoid
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

input=torch.tensor([[1,-0.5],
                    [-1,3]])
intput=torch.reshape(input,(-1,1,2,2))
print(intput.shape)

dataset=torchvision.datasets.CIFAR10('test_pytorch/dataset',train=False,download = False,transform=torchvision.transforms.ToTensor())
dataloader=DataLoader(dataset,batch_size=64)


class Bobo(nn.Module):
    def __init__(self):
        super(Bobo,self).__init__()
        self.sigmoid1=Sigmoid()
    
    def forward(self,input):
        output=self.sigmoid1(input)
        return output

bobo=Bobo()
writer=SummaryWriter("../logs_relu")
step=0

for data in dataloader:
    imgs,targets=data
    writer.add_images("input",imgs,global_step=step)
    output=bobo(imgs)
    writer.add_images("output",imgs,step)
    step+=1

writer.close()
