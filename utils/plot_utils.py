import matplotlib.pyplot as plt
import os
from utils.config import Config

def plot_training_history(train_losses, train_accs, val_losses, val_accs, 
                          early_stop_epoch, model_name, save_dir=None):
    if save_dir is None:
        save_dir = Config.RESULTS_DIR
    
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(epochs, train_losses, label='Train Loss', marker='o', linewidth=2, markersize=4)
    axes[0].plot(epochs, val_losses, label='Val Loss', marker='s', linewidth=2, markersize=4)
    
    if early_stop_epoch is not None and early_stop_epoch <= len(train_losses):
        axes[0].axvline(x=early_stop_epoch, color='red', linestyle='--', linewidth=2, alpha=0.7)
        axes[0].text(early_stop_epoch, max(max(train_losses), max(val_losses)) * 0.95, 
                    f'Early Stop\n(Epoch {early_stop_epoch})', 
                    ha='center', va='top', fontsize=10, 
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{model_name.capitalize()} Model - Training Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, train_accs, label='Train Acc', marker='o', linewidth=2, markersize=4)
    axes[1].plot(epochs, val_accs, label='Val Acc', marker='s', linewidth=2, markersize=4)
    
    if early_stop_epoch is not None and early_stop_epoch <= len(train_accs):
        axes[1].axvline(x=early_stop_epoch, color='red', linestyle='--', linewidth=2, alpha=0.7)
        axes[1].text(early_stop_epoch, min(min(train_accs), min(val_accs)) + 
                    (max(max(train_accs), max(val_accs)) - min(min(train_accs), min(val_accs))) * 0.05, 
                    f'Early Stop\n(Epoch {early_stop_epoch})', 
                    ha='center', va='bottom', fontsize=10, 
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title(f'{model_name.capitalize()} Model - Training Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f'{model_name}_training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f'{model_name.capitalize()} training history saved to {save_path}')
