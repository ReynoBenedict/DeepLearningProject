import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from PIL import Image
from utils.config import Config

def simple_collate(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels)
    return images, labels

def get_train_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(Config.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(Config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class TinyImageNetDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item['image']
        
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image = self.transform(image)
        label = item['label']
        
        return image, label

def load_tinyimagenet_100():
    print('Loading TinyImageNet from HuggingFace...')
    dataset = load_dataset('Maysee/tiny-imagenet')
    
    print('Filtering to 100 classes and remapping labels...')
    train_dataset = dataset['train']
    valid_dataset = dataset['valid']
    
    unique_labels = sorted(set(train_dataset['label']))
    selected_labels = unique_labels[:100]
    label_mapping = {old_label: new_label for new_label, old_label in enumerate(selected_labels)}
    
    def filter_and_remap(example):
        if example['label'] in selected_labels:
            example['label'] = label_mapping[example['label']]
            return True
        return False
    
    train_filtered = train_dataset.filter(filter_and_remap, num_proc=1)
    valid_filtered = valid_dataset.filter(filter_and_remap, num_proc=1)
    
    print(f'Subsampling to {Config.TRAIN_SUBSET_SIZE} train and {Config.VAL_SUBSET_SIZE} val samples...')
    train_filtered = train_filtered.shuffle(seed=42).select(range(min(Config.TRAIN_SUBSET_SIZE, len(train_filtered))))
    valid_filtered = valid_filtered.shuffle(seed=42).select(range(min(Config.VAL_SUBSET_SIZE, len(valid_filtered))))
    
    print(f'Train samples: {len(train_filtered)}')
    print(f'Validation samples: {len(valid_filtered)}')
    
    return train_filtered, valid_filtered

def get_dataloaders():
    train_hf, val_hf = load_tinyimagenet_100()
    
    train_transform = get_train_transforms()
    val_transform = get_val_transforms()
    
    train_dataset = TinyImageNetDataset(train_hf, train_transform)
    val_dataset = TinyImageNetDataset(val_hf, val_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=simple_collate
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=simple_collate
    )
    
    return train_loader, val_loader
