# models.py
import torch
import torch.nn as nn
from torchvision import models

class SkinClassifier(nn.Module):
    def __init__(self, num_classes, backbone='resnet'):
        super(SkinClassifier, self).__init__()
        self.backbone_type = backbone
        
        if backbone == 'efficientnet':
            self.model = models.efficientnet_b4(pretrained=True)
            in_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Sequential(
                nn.Dropout(p=0.4, inplace=True),
                nn.Linear(in_features, num_classes)
            )
        else:
            self.model = models.resnet18(pretrained=True)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes)
            )

    def forward(self, x):
        return self.model(x)

def load_fine_tuned_model(weight_path, num_classes, backbone, device):
    model = SkinClassifier(num_classes=num_classes, backbone=backbone)
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model