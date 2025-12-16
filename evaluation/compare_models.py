import torch
import matplotlib.pyplot as plt
import os
from utils.config import Config

def plot_training_curves(baseline_history, improved_history):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    baseline_train_loss = baseline_history['train_losses']
    baseline_val_loss = baseline_history['val_losses']
    baseline_train_acc = baseline_history['train_accs']
    baseline_val_acc = baseline_history['val_accs']
    
    improved_train_loss = improved_history['train_losses']
    improved_val_loss = improved_history['val_losses']
    improved_train_acc = improved_history['train_accs']
    improved_val_acc = improved_history['val_accs']
    
    epochs_baseline = range(1, len(baseline_train_loss) + 1)
    epochs_improved = range(1, len(improved_train_loss) + 1)
    
    axes[0, 0].plot(epochs_baseline, baseline_train_loss, label='Baseline Train', marker='o', linewidth=2)
    axes[0, 0].plot(epochs_improved, improved_train_loss, label='Improved Train', marker='s', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs_baseline, baseline_val_loss, label='Baseline Val', marker='o', linewidth=2)
    axes[0, 1].plot(epochs_improved, improved_val_loss, label='Improved Val', marker='s', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Loss', fontsize=12)
    axes[0, 1].set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(epochs_baseline, baseline_train_acc, label='Baseline Train', marker='o', linewidth=2)
    axes[1, 0].plot(epochs_improved, improved_train_acc, label='Improved Train', marker='s', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 0].set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(epochs_baseline, baseline_val_acc, label='Baseline Val', marker='o', linewidth=2)
    axes[1, 1].plot(epochs_improved, improved_val_acc, label='Improved Val', marker='s', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 1].set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(Config.RESULTS_DIR, 'training_curves_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f'Training curves saved to {save_path}')

def print_comparison_summary(baseline_acc, improved_acc):
    print('\n' + '='*60)
    print('MODEL COMPARISON SUMMARY')
    print('='*60)
    print(f'Baseline Model Accuracy:  {baseline_acc:.2f}%')
    print(f'Improved Model Accuracy:  {improved_acc:.2f}%')
    print(f'Improvement:              {improved_acc - baseline_acc:+.2f}%')
    print('='*60)
    
    if improved_acc > baseline_acc:
        print('✓ Improved model performs BETTER than baseline')
    elif improved_acc < baseline_acc:
        print('✗ Improved model performs WORSE than baseline')
    else:
        print('= Models perform equally')
    
    print('='*60 + '\n')
