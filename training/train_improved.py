import torch
import torch.nn as nn
import torch.optim as optim
import os

from models.convnext_cross_attention import ConvNeXtCrossAttention
from data.hf_dataset_loader import get_dataloaders
from utils.config import Config
from utils.early_stopping import EarlyStopping
from utils.plot_utils import plot_training_history

def train_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRADIENT_CLIP_MAX_NORM)
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def train_improved():
    Config.create_dirs()
    device = Config.DEVICE
    print(f'Using device: {device}')
    
    train_loader, val_loader = get_dataloaders()
    
    model = ConvNeXtCrossAttention(
        num_classes=Config.NUM_CLASSES,
        freeze_backbone=Config.FREEZE_BACKBONE,
        dropout=Config.DROPOUT_RATE
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.3,
        patience=1
    )
    
    scaler = torch.cuda.amp.GradScaler()
    
    early_stopping = EarlyStopping(patience=Config.PATIENCE, min_delta=Config.MIN_DELTA)
    
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    print('\n=== Training Improved Model with Cross-Attention ===')
    print(f'Regularization: Dropout={Config.DROPOUT_RATE}, LabelSmoothing={Config.LABEL_SMOOTHING}')
    print(f'Weight Decay={Config.WEIGHT_DECAY}, GradClip={Config.GRADIENT_CLIP_MAX_NORM}')
    print(f'Backbone: Frozen\n')
    
    for epoch in range(Config.NUM_EPOCHS):
        print(f'Epoch {epoch+1}/{Config.NUM_EPOCHS}')
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        scheduler.step(val_loss)
        
        early_stopping(val_loss, model, epoch=epoch+1)
        if early_stopping.early_stop:
            break
        print()
    
    early_stopping.load_best_model(model)
    
    checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, 'improved_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs
    }, checkpoint_path)
    
    print(f'Improved model saved to {checkpoint_path}')
    
    # Generate training history plot
    print('\nGenerating improved training history plot...')
    plot_training_history(
        train_losses, train_accs, val_losses, val_accs,
        early_stop_epoch=early_stopping.early_stop_epoch,
        model_name='improved'
    )
    
    return model, train_losses, train_accs, val_losses, val_accs

if __name__ == '__main__':
    train_improved()
