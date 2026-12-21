import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import models, transforms


transforms_list = [
    transforms.RandomRotation(degrees=45),
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
    transforms.ColorJitter(brightness=0.5, contrast=0.5),
]


def tensor_display(img_torch):

    img_np = img_torch.squeeze(0).permute(1, 2, 0).cpu().numpy()

    plt.figure()
    plt.imshow(img_np, interpolation='bicubic')
    plt.show()


def tensor_load(filename):

    img_np = plt.imread(filename)

    if img_np.max() > 1 :
        img_np = img_np/img_np.max()

    img_tensor = torch.tensor(img_np, dtype=torch.float, device=device, requires_grad=False).permute(2, 0, 1).unsqueeze(0)

    return img_tensor



def build_model(model_name, freeze_backbone=True, dropout_rate=0.3):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    else:
        raise ValueError(f"Model not supported: {model_name}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if model_name == "resnet18":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 1),
        )
    elif model_name == "mobilenet_v3_large":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 1),
        )

    return model

def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")



def plot_history(history, save_path="models/training_curve.png"):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    #Loss Plot
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True)

    #Accuracy Plot
    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Curves saved : {save_path}")



