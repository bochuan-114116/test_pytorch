import torchvision
from torch import nn
#train_data=torchvision.datasets.ImageNet('test_pytorch/data_imge_net',split='train',download=True,transform=torchvision.transforms.ToTensor())
vgg16_false=torchvision.models.vgg16(pretrained=False)
vgg16_true=torchvision.models.vgg16(pretrained=True)
print(vgg16_true)
dataset=torchvision.datasets.CIFAR10('test_pytorch/dataset',train=True,download = False,transform=torchvision.transforms.ToTensor())

#dataloader=DataLoader(dataset,batch_size=64,drop_last=True)
vgg16_true.classifier.add_module('add_linear',nn.Linear(1000,10))
print(vgg16_true)
print(vgg16_false)
vgg16_false.classifier[6]=nn.Linear(4096,10)
print(vgg16_false)
