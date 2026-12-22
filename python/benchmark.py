import sys
import time
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from utils import build_model

image_path = sys.argv[1] if len(sys.argv) > 1 else "bottle_custom/val_custom/defective/broken_large_007.png"
model_pth = "models/best_bottle_model.pth"
model_onnx = "models/bottle_model.onnx"
N_RUNS = 100

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

img = Image.open(image_path).convert("RGB")
x = transform(img).unsqueeze(0)
x_np = x.numpy()

def measure(fn, device_type="cpu"):
    for _ in range(10):
        out = fn()
    if device_type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(N_RUNS):
        out = fn()
    if device_type == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) / N_RUNS * 1000, out

checkpoint = torch.load(model_pth, weights_only=False, map_location="cpu")
state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
base_model = build_model("resnet18", freeze_backbone=True, dropout_rate=0.3)
base_model.load_state_dict(state_dict)
model_cpu = nn.Sequential(base_model, nn.Sigmoid()).eval()

with torch.no_grad():
    pt_cpu_ms, pt_cpu_out = measure(lambda: model_cpu(x))
    prob_pt_cpu = pt_cpu_out.item()

session = ort.InferenceSession(model_onnx)
ort_ms, ort_out = measure(lambda: session.run(None, {"input": x_np}))
prob_ort = float(ort_out[0][0][0])

print(f"Image           : {image_path}")
print(f"PyTorch CPU     : {pt_cpu_ms:.2f} ms | prob = {prob_pt_cpu:.6f}")
print(f"ONNX Runtime Py : {ort_ms:.2f} ms | prob = {prob_ort:.6f}")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    model_mps = model_cpu.to(device)
    x_mps = x.to(device)
    with torch.no_grad():
        pt_mps_ms, pt_mps_out = measure(lambda: model_mps(x_mps), device_type="mps")
        prob_pt_mps = pt_mps_out.item()
    print(f"PyTorch MPS     : {pt_mps_ms:.2f} ms | prob = {prob_pt_mps:.6f}")