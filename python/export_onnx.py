import torch
import torch.nn as nn 
from utils import build_model
import onnxruntime as ort
import numpy as np


checkpoint_path="models/best_bottle_model.pth"
device = torch.device("cpu")


checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
model = build_model(model_name="resnet18", freeze_backbone=True, dropout_rate=0.3)
model.load_state_dict(state_dict)
model.to(device)



model = nn.Sequential(
    model,
    nn.Sigmoid(),
)
model.eval()


onnx_path = "models/bottle_model.onnx"

dummy_input = torch.randn(1, 3, 224, 224, device=device)
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=18,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["probability"],
    dynamo=True
    )
print(f"ONNX Model exported : {onnx_path}")


with torch.no_grad():
    pt_out = model(dummy_input).numpy()

session = ort.InferenceSession(onnx_path)
ort_out = session.run(None, {"input": dummy_input.numpy()})[0]

max_diff = np.max(np.abs(pt_out - ort_out))
print(f"PyTorch Output : {pt_out[0][0]:.6f} | ONNX Output: {ort_out[0][0]:.6f} | Max gap : {max_diff:.2e}")