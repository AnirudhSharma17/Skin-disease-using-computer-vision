# run_evaluation.py
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from PIL import ImageFile

# Import our custom classifier structural configuration
from models import SkinClassifier

# Fix truncated image drops dynamically
ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_DIR = "./Skin Disease Dataset for Federated Learning"  # Matches your root folder naming
TEST_DIR = os.path.join(DATASET_DIR, "global_test")
MODEL_WEIGHTS_PATH = "./fine_tuned_skin_model.pth"
BACKBONE = "resnet"  # Ensure this matches your training file setup
BATCH_SIZE = 16

def evaluate_global_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Assessment running on execution engine device: {device}")
    
    if not os.path.exists(TEST_DIR):
        print(f"❌ Path Error: Unable to locate target testing folder path at '{TEST_DIR}'")
        return

    if not os.path.exists(MODEL_WEIGHTS_PATH):
        print(f"❌ Weight Asset Error: Missing file '{MODEL_WEIGHTS_PATH}'. Run fine-tuning first.")
        return

    # Standard testing transformation pipeline parameters
    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load images directly from the subfolders
    print("📦 Parsing global_test subdirectories...")
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    global_classes = test_dataset.classes
    print(f"🎯 Detected {len(global_classes)} categorical evaluation labels.")

    # Load structural layout and parameters
    print("🧠 Mapping model weight layer paths...")
    model = SkinClassifier(num_classes=len(global_classes), backbone=BACKBONE)
    state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    print("🚀 Computing categorical predictions over testing data elements...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Extract performance metrics
    acc = accuracy_score(all_labels, all_preds)
    print("\n========================================================")
    print(f"📊 GLOBAL TESTING SET TARGET ACCURACY: {acc:.2%}")
    print("========================================================\n")
    
    print("📋 Medical Classification Analysis Matrix:")
    print(classification_report(all_labels, all_preds, target_names=global_classes))

    # Construct and save Confusion Matrix plot diagram
    print("🎨 Generating confusion matrix plot diagram...")
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=global_classes, 
                yticklabels=global_classes)
    plt.title('Dermatology Model Confusion Matrix (Global Test Dataset)')
    plt.ylabel('True Disease Diagnostic Label')
    plt.xlabel('AI Predicted Diagnosis Designation')
    
    output_image_path = './evaluation_confusion_matrix.png'
    plt.savefig(output_image_path, bbox_inches='tight', dpi=300)
    print(f"💾 Evaluation matrix visualization plot saved to: {output_image_path}")

if __name__ == "__main__":
    evaluate_global_model()