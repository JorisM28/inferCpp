import os
import torch
from torch import nn 
from utils import build_model, get_device
from torchvision import transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve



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

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


    return val_dataloader



def predict(model, dataloader, criterion, device=None):

    if device is None:
        device = get_device()

    all_logits, all_labels = [], []
    running_loss, total = 0.0, 0

    with torch.no_grad():

        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)


            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)

            total += images.size(0)

            all_logits.append(logits.squeeze(1).cpu())
            all_labels.append(labels.squeeze(1).cpu())

    all_logits = torch.cat(all_logits).numpy()
    all_labels = torch.cat(all_labels).numpy()
    mean_loss = running_loss / max(total, 1)

    y_true = all_labels.astype(int) 
    y_score = torch.sigmoid(torch.from_numpy(all_logits)).numpy()


    return y_true, y_score


def plot_results(y_true, y_pred, y_score, save_path="models/evaluation.png"):
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, y_score)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1], ["defective", "good"])
    ax1.set_yticks([0, 1], ["defective", "good"])
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Real")
    ax1.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    ax2.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax2.plot([0, 1], [0, 1], "k--")
    ax2.set_title("ROC curve (positive class = good)")
    ax2.set_xlabel("False positive rate")
    ax2.set_ylabel("True positive rate")
    ax2.legend(loc="lower right")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Fig saved : {save_path}")


def main():
    device = get_device()
    val_dataloader = get_val_dataloader("bottle_custom/val_custom")
    model = load_model("models/best_bottle_model.pth", device=device)
    criterion = nn.BCEWithLogitsLoss()

    y_true, y_score = predict(model, val_dataloader, criterion, device=device)
    y_pred = (y_score >= 0.5).astype(int)

    print(classification_report(y_true, y_pred, target_names=["defective", "good"], zero_division=0))
    print(f"ROC-AUC : {roc_auc_score(y_true, y_score):.4f}")

    plot_results(y_true, y_pred, y_score, save_path="models/evaluation.png")


if __name__ == "__main__":
    main()