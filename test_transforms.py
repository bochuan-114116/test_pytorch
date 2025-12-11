
from PIL import Image
from sympy import Sum
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

img_path="test_pytorch\\hymenoptera_data\\train\\ants\\0013035.jpg"
img=Image.open(img_path)
writer =SummaryWriter("logs")
tensor_trans=transforms.ToTensor()
tensor_img=tensor_trans(img)

writer.add_image("Tensor_img",tensor_img)
writer.close()
