# train_and_save.py
import os
import torch
import torch.nn as nn
from utils import get_client_loaders
from models import SkinClassifier

DATASET_DIR = "Skin Disease Dataset for Federated Learning"
SAVE_PATH = "./fine_tuned_skin_model.pth"
BACKBONE = "resnet" # Change to 'efficientnet' if preferred
EPOCHS = 15
BATCH_SIZE = 32

def run_fine_tuning():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training starting on execution device: {device}")
    
    clients = sorted([f for f in os.listdir(DATASET_DIR) if f.startswith("client_")])
    sample_client = clients[0]
    _, _, global_classes = get_client_loaders(DATASET_DIR, sample_client)
    num_classes = len(global_classes)
    
    # Initialize unified framework model
    model = SkinClassifier(num_classes=num_classes, backbone=BACKBONE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # Simple training run combining client partitions sequentially
    for client in clients:
        print(f"\n Fine-tuning on local data blocks from: {client}")
        train_loader, _, _ = get_client_loaders(DATASET_DIR, client, batch_size=BATCH_SIZE)
        
        if train_loader is None:
            continue
            
        model.train()
        for epoch in range(EPOCHS):
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * images.size(0)
                
            print(f"   Epoch {epoch+1}/{EPOCHS} - Loss: {running_loss / len(train_loader.dataset):.4f}")
            
    # Save optimized model parameters
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\n✅ Fine-tuning completed successfully! Model weights saved to: {SAVE_PATH}")

if __name__ == "__main__":
    run_fine_tuning()