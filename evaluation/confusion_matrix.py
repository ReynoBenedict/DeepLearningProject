import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
from utils.config import Config

def plot_confusion_matrix(y_true, y_pred, model_name='model', save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues', 
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(Config.RESULTS_DIR, f'{model_name}_confusion_matrix.png')
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f'Confusion matrix saved to {save_path}')
    
    return cm

def compute_per_class_accuracy(y_true, y_pred, num_classes=100):
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    return per_class_acc
