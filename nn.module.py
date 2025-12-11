import torch
from torch import nn

class BoBo(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,input):
        output=input+1
        return output

bobo=BoBo()
x=torch.tensor(1.0)
output=bobo(x)
print(output)