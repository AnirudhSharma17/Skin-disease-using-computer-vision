# utils.py
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
from torchvision import transforms

# FIX: Global patch to bypass corrupt or truncated image drops
ImageFile.LOAD_TRUNCATED_IMAGES = True

class FederatedSkinDataset(Dataset):
    """
    Custom Dataset to parse individual client subdirectories dynamically.
    """
    def __init__(self, client_dir, transform=None):
        self.client_dir = client_dir
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(client_dir) if os.path.isdir(os.path.join(client_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.samples = []
        for cls_name in self.classes:
            cls_path = os.path.join(client_dir, cls_name)
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_path, img_name), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Secondary fallback: return a blank tensor image if file is completely unreadable
            image = Image.new('RGB', (224, 224), color='black')
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_client_loaders(base_path, client_name, batch_size=16):
    """
    Generates Train/Val loaders for an isolated client node.
    """
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    client_dir = os.path.join(base_path, client_name)
    full_dataset = FederatedSkinDataset(client_dir, transform=train_transforms)
    
    if len(full_dataset) == 0:
        return None, None, []
        
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, full_dataset.classes