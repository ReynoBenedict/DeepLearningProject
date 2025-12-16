import torch

torch.backends.cudnn.benchmark = True

class Config:
    NUM_CLASSES = 100
    IMG_SIZE = 224
    
    BATCH_SIZE = 128
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 5e-4
    
    DEVICE = torch.device("cuda:0")
    USE_AMP = True
    
    DROPOUT_RATE = 0.6
    LABEL_SMOOTHING = 0.15
    FREEZE_BACKBONE = True
    
    ATTENTION_HEADS = 8
    ATTENTION_DIM = 768
    
    PATIENCE = 3
    MIN_DELTA = 0.01
    
    GRADIENT_CLIP_MAX_NORM = 1.0
    
    TRAIN_SUBSET_SIZE = 5000
    VAL_SUBSET_SIZE = 1000
    
    CHECKPOINT_DIR = 'checkpoints'
    RESULTS_DIR = 'results'
    
    @staticmethod
    def create_dirs():
        import os
        os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)
