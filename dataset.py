import os
import glob
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import random

class UnsupervisedDehazeDataset(Dataset):
    def __init__(self, root_dir, image_size=256):
        self.root_dir = root_dir
        self.dir_A = os.path.join(root_dir, "trainA") # Hazy
        self.dir_B = os.path.join(root_dir, "trainB") # Clean
        
        self.files_A = sorted(glob.glob(os.path.join(self.dir_A, "*.*")))
        self.files_B = sorted(glob.glob(os.path.join(self.dir_B, "*.*")))
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __getitem__(self, index):
        # Unpaired 데이터 로드를 위한 랜덤 인덱싱 처리
        file_A = self.files_A[index % len(self.files_A)]
        file_B = random.choice(self.files_B) if len(self.files_B) > 0 else file_A
        
        img_A = Image.open(file_A).convert("RGB")
        img_B = Image.open(file_B).convert("RGB")
        
        return {"A": self.transform(img_A), "B": self.transform(img_B)}

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))