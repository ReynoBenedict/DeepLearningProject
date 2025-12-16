import torch
import os
from utils.config import Config
from data.hf_dataset_loader import get_dataloaders
from models.convnext_baseline import ConvNeXtBaseline
from models.convnext_cross_attention import ConvNeXtCrossAttention
from training.train_baseline import train_baseline
from training.train_improved import train_improved
from evaluation.metrics import compute_accuracy
from evaluation.confusion_matrix import plot_confusion_matrix
from evaluation.compare_models import plot_training_curves, print_comparison_summary

def main():
    print('\n' + '='*60)
    print('ConvNeXt-Tiny TinyImageNet-100 Classification')
    print('GPU-Accelerated Training with Data Augmentation')
    print('='*60 + '\n')
    
    Config.create_dirs()
    device = Config.DEVICE
    
    print(f'Device: {device}')
    print(f'CUDA Available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Mixed Precision: {Config.USE_AMP}')
    print(f'Batch Size: {Config.BATCH_SIZE}')
    print(f'Max Epochs: {Config.NUM_EPOCHS}')
    print(f'Learning Rate: {Config.LEARNING_RATE}')
    print(f'Early Stopping Patience: {Config.PATIENCE}')
    print(f'Train Subset: {Config.TRAIN_SUBSET_SIZE} samples')
    print(f'Val Subset: {Config.VAL_SUBSET_SIZE} samples\n')
    
    baseline_checkpoint = os.path.join(Config.CHECKPOINT_DIR, 'baseline_model.pth')
    improved_checkpoint = os.path.join(Config.CHECKPOINT_DIR, 'improved_model.pth')
    
    if os.path.exists(baseline_checkpoint):
        print('Loading baseline model from checkpoint...')
        baseline_model = ConvNeXtBaseline(
            num_classes=Config.NUM_CLASSES,
            freeze_backbone=Config.FREEZE_BACKBONE
        ).to(device)
        
        checkpoint = torch.load(baseline_checkpoint, map_location=device)
        baseline_model.load_state_dict(checkpoint['model_state_dict'])
        
        baseline_history = {
            'train_losses': checkpoint['train_losses'],
            'train_accs': checkpoint['train_accs'],
            'val_losses': checkpoint['val_losses'],
            'val_accs': checkpoint['val_accs']
        }
    else:
        print('Training baseline model...\n')
        baseline_model, train_losses, train_accs, val_losses, val_accs = train_baseline()
        
        baseline_history = {
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_losses': val_losses,
            'val_accs': val_accs
        }
    
    if os.path.exists(improved_checkpoint):
        print('Loading improved model from checkpoint...')
        improved_model = ConvNeXtCrossAttention(
            num_classes=Config.NUM_CLASSES,
            freeze_backbone=Config.FREEZE_BACKBONE,
            dropout=Config.DROPOUT_RATE
        ).to(device)
        
        checkpoint = torch.load(improved_checkpoint, map_location=device)
        improved_model.load_state_dict(checkpoint['model_state_dict'])
        
        improved_history = {
            'train_losses': checkpoint['train_losses'],
            'train_accs': checkpoint['train_accs'],
            'val_losses': checkpoint['val_losses'],
            'val_accs': checkpoint['val_accs']
        }
    else:
        print('Training improved model with cross-attention...\n')
        improved_model, train_losses, train_accs, val_losses, val_accs = train_improved()
        
        improved_history = {
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_losses': val_losses,
            'val_accs': val_accs
        }
    
    print('\n' + '='*60)
    print('EVALUATION')
    print('='*60 + '\n')
    
    _, val_loader = get_dataloaders()
    
    print('Evaluating baseline model...')
    baseline_acc, baseline_preds, baseline_labels = compute_accuracy(
        baseline_model, val_loader, device
    )
    
    print('Evaluating improved model...')
    improved_acc, improved_preds, improved_labels = compute_accuracy(
        improved_model, val_loader, device
    )
    
    print('\nGenerating confusion matrices...')
    plot_confusion_matrix(baseline_labels, baseline_preds, model_name='baseline')
    plot_confusion_matrix(improved_labels, improved_preds, model_name='improved')
    
    print('\nGenerating training curves comparison...')
    plot_training_curves(baseline_history, improved_history)
    
    print_comparison_summary(baseline_acc, improved_acc)
    
    print('All results saved to:', Config.RESULTS_DIR)
    print('\nDone!\n')

if __name__ == '__main__':
    main()
