from torch.utils.data import Dataset
from PIL import Image
class MyData(Dataset):
    def __init__(self):
        self.samples = [1, 2, 3, 4, 5]  # 示例数据
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]