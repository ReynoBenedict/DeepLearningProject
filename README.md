# TinyImageNet-100 Classification with ConvNeXt

## Project Structure

```
project_root/
│
├── models/
│   ├── convnext_baseline.py          # Baseline ConvNeXt-Tiny model
│   ├── convnext_cross_attention.py   # ConvNeXt with Cross-Attention
│
├── training/
│   ├── train_baseline.py             # Baseline training script
│   ├── train_improved.py             # Improved model training script
│
├── evaluation/
│   ├── metrics.py                    # Accuracy computation
│   ├── confusion_matrix.py           # Confusion matrix generation
│   ├── compare_models.py             # Model comparison utilities
│
├── utils/
│   ├── config.py                     # Configuration settings
│   ├── plot_utils.py                 # Training history plotting
│   ├── early_stopping.py             # Early stopping implementation
│
├── data/
│   ├── hf_dataset_loader.py          # HuggingFace dataset loader
│
└── main.py                            # Main entry point
```

## Dataset

- **Source**: HuggingFace `Maysee/tiny-imagenet`
- **Classes**: 100 (filtered from TinyImageNet-200)
- **Loading**: Automatic via `datasets.load_dataset()`
- **No local files required**

## Models

### 1. Baseline ConvNeXt
- Pretrained ConvNeXt-Tiny backbone (frozen)
- Simple classifier head
- 100 output classes

### 2. ConvNeXt + Cross-Attention
- Pretrained ConvNeXt-Tiny backbone (frozen)
- Cross-attention module
- Enhanced feature extraction
- Overfitting mitigation:
  - Dropout (0.6)
  - Weight decay (5e-4)
  - Label smoothing (0.15)
  - Gradient clipping (1.0)
  - Data augmentation
  - Early stopping

## Usage

Run the entire pipeline:

```bash
python main.py
```

This will:
1. Load TinyImageNet-100 from HuggingFace
2. Build DataLoaders
3. Train baseline model
4. Train improved model with cross-attention
5. Evaluate both models
6. Generate comparison plots and confusion matrices

## Configuration

All settings in `utils/config.py`:
- `NUM_CLASSES = 100`
- `BATCH_SIZE = 128`
- `NUM_EPOCHS = 50`
- `LEARNING_RATE = 1e-3`
- `DROPOUT_RATE = 0.6`
- `LABEL_SMOOTHING = 0.15`
- `WEIGHT_DECAY = 5e-4`
- `PATIENCE = 3` (early stopping)
- `MIN_DELTA = 0.01` (early stopping)

## Requirements

- PyTorch
- torchvision
- datasets (HuggingFace)
- tqdm
- matplotlib
- seaborn
- scikit-learn
- numpy
- Pillow
