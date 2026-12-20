import os
import torch
from torch import nn
from torchvision import transforms, models
import torchvision.datasets as datasets
from torch.utils.data import DataLoader


transforms_list = [
    transforms.RandomRotation(degrees=45),
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
    transforms.ColorJitter(brightness=0.5, contrast=0.5),
]


def get_dataloaders(data_dir, img_size=224, batch_size=16):
    train_dir = os.path.join(data_dir, "train_custom")
    val_dir = os.path.join(data_dir, "val_custom")

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomChoice(transforms_list),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

    nb_class_0 = train_dataset.targets.count(0)
    nb_class_1 = train_dataset.targets.count(1)

    pos_weight = torch.tensor([nb_class_0 / nb_class_1], dtype=torch.float32)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, val_dataloader, pos_weight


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


def train_epoch(model, dataloader, criterion, optimizer, device=None):
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model.to(device)
    model.train()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        running_correct += (preds == labels).sum().item()
        total_samples += images.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    print(f"Train Loss : {epoch_loss:.4f} | Train Acc : {epoch_acc:.4f}")

    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device=None):
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model.to(device)
    model.eval()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            running_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    print(f"Val Loss   : {epoch_loss:.4f} | Val Acc   : {epoch_acc:.4f}")

    return epoch_loss, epoch_acc


def save_checkpoint(model, save_path, epoch, best_metric):
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "best_metric": best_metric,
    }

    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved: {save_path} (epoch {epoch}, best score : {best_metric:.4f})")


def main():
    data_dir = "bottle_custom"
    img_size = 224
    batch_size = 16
    num_epochs = 25
    learning_rate = 1e-3
    model_name = "resnet18"
    save_path = "models/best_bottle_model.pth"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on {device}")

    train_dataloader, val_dataloader, pos_weight = get_dataloaders(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
    )

    model = build_model(model_name=model_name, freeze_backbone=True, dropout_rate=0.3)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
    )

    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{num_epochs} ---")

        train_loss, train_acc = train_epoch(model, train_dataloader, criterion, optimizer, device)
        val_loss, val_acc = validate_epoch(model, val_dataloader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, save_path, epoch, best_val_loss)


if __name__ == "__main__":
    main()