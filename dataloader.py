from torch.utils.tensorboard import SummaryWriter
import torchvision
#准备测试数据集
from torch.utils.data import DataLoader

test_data=torchvision.datasets.CIFAR10("./test_pytorch/dataset",train=False,transform=torchvision.transforms.ToTensor())
test_loader=DataLoader(dataset=test_data,batch_size=64,shuffle=True,num_workers=0,drop_last=True)#batch_size=4从dataset中取出4张图片
#测试数据集中第一张图片及target作为返回
img,target=test_data[0]
print(img.shape)
print(target)

writer=SummaryWriter('dataloader')
for epoch in range(2):
    step=0
    # 遍历test_loader中的批次数据
    for data in test_loader:
        # 后续可添加对data的处理（如取出图像和标签）
        imgs, targets = data
        # 示例：打印批次中图像的形状
        #print(imgs.shape)
        #print(targets)
        writer.add_images('Epoch:{}'.format(epoch),imgs,step)
        step=step+1
writer.close()
