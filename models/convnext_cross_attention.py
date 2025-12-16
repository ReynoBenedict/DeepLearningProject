import torch
import torch.nn as nn

try:
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    WEIGHTS_AVAILABLE = True
except ImportError:
    from torchvision.models import convnext_tiny
    WEIGHTS_AVAILABLE = False

class CrossAttentionModule(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, dropout=0.5):
        super(CrossAttentionModule, self).__init__()
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, query, key_value):
        attn_output, _ = self.multihead_attn(query, key_value, key_value)
        x = self.norm1(query + attn_output)
        
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        return x

class ConvNeXtCrossAttention(nn.Module):
    def __init__(self, num_classes=100, freeze_backbone=True, dropout=0.5):
        super(ConvNeXtCrossAttention, self).__init__()
        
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
        
        self.feature_adapter = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(start_dim=2),
        )
        
        self.spatial_proj = nn.Linear(in_features, in_features)
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_proj = nn.Linear(in_features, in_features)
        
        self.cross_attention = CrossAttentionModule(
            embed_dim=in_features,
            num_heads=8,
            dropout=dropout
        )
        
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
        feature_maps = self.backbone.features(x)
        
        spatial_features = self.feature_adapter(feature_maps)
        spatial_features = spatial_features.transpose(1, 2)
        spatial_features = self.spatial_proj(spatial_features)
        
        global_features = self.global_pool(feature_maps)
        global_features = global_features.flatten(1).unsqueeze(1)
        global_features = self.global_proj(global_features)
        
        attended_features = self.cross_attention(spatial_features, global_features)
        
        pooled_features = attended_features.mean(dim=1)
        
        output = self.classifier(pooled_features)
        
        return output
