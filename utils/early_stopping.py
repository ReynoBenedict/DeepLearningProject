import numpy as np
import torch

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None
        self.early_stop_epoch = None
        
    def __call__(self, val_loss, model, epoch=None):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            improvement = self.best_loss - val_loss
            if self.verbose:
                if improvement > 0:
                    print(f'EarlyStopping counter: {self.counter}/{self.patience} (improvement {improvement:.4f} < min_delta {self.min_delta})')
                else:
                    print(f'EarlyStopping counter: {self.counter}/{self.patience} (loss increased by {-improvement:.4f})')
            if self.counter >= self.patience:
                self.early_stop = True
                self.early_stop_epoch = epoch
                if self.verbose:
                    print(f'\n[EARLY STOP] Validation loss saturated. Training stopped at epoch {epoch}.')
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            self.counter = 0
            
    def save_checkpoint(self, model):
        if self.verbose:
            print(f'Validation loss decreased to {self.best_loss:.6f}. Saving model...')
        self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
    def load_best_model(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
