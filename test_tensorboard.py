from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image
Writer=SummaryWriter("logs")
image_path=r"test_pytorch\hymenoptera_data\train\ants\0013035.jpg"
img_PIL=Image.open(image_path)
img_array=np.array(img_PIL)
print(type(img_array))
print(img_array.shape)

Writer.add_image("test",img_array,3, dataformats='HWC')
for i in range(100):
    Writer.add_scalar("y=x",i,i)
Writer.close()