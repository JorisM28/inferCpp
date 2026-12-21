import torch
from torch import nn 
from utils import build_model, get_device, transforms_list
from torchvision import transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader




def load_model(checkpoint_path, device=None):

    if device is None:
        device = get_device()

    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
    
    model = build_model(model_name="resnet18", freeze_backbone=True, dropout_rate=0.3)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model



def get_val_dataloader(val_dir, img_size=224, batch_size=16):

    val_transform = transforms.Compsoe([
        transforms.Resize((img_size, img_size)),
        transforms.RandomChoice(transforms_list),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)


    return val_dataloader



def predict(model, dataloader, device=None):


    return y_true, y_score