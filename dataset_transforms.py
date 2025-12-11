import torchvision


train_set=torchvision.datasets.CIFAR10(root="./test_pytorch/dataset",train=True,download=True)
test_set=torchvision.datasets.CIFAR10(root="./test_pytorch/dataset",train=False,download=True)
   

