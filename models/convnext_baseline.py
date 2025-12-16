import torch
import torch.nn as nn

try:
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    WEIGHTS_AVAILABLE = True
except ImportError:
    from torchvision.models import convnext_tiny
    WEIGHTS_AVAILABLE = False

class ConvNeXtBaseline(nn.Module):
    def __init__(self, num_classes=100, freeze_backbone=True, dropout=0.5):
        super(ConvNeXtBaseline, self).__init__()
        
        if WEIGHTS_AVAILABLE:
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            self.backbone = convnext_tiny(weights=weights)
        else:
            self.backbone = convnext_tiny(pretrained=True)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        if hasattr(self.backbone.classifier, '__getitem__'):
            in_features = self.backbone.classifier[2].in_features
        else:
            in_features = self.backbone.classifier.in_features
        
        self.backbone.classifier = nn.Identity()
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone.features(x)
        features = self.global_pool(features)
        features = features.flatten(1)
        output = self.classifier(features)
        return output
