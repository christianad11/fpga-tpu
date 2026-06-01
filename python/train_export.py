"""
train_export.py
===============
Train a tiny 2-layer MLP on 16x16 downscaled MNIST, quantize weights to INT8,
and export four Verilog-2001 ROM files into tpu 16x16/:
    ../weight_rom_l1.v   (256x64 = 16384 INT8 values)
    ../weight_rom_l2.v   (64x10  =   640 INT8 values)
    ../bias_rom_l1.v     (64 INT32 values)
    ../bias_rom_l2.v     (10 INT32 values)
    ../actv_shift.txt    (ACTV_SHIFT integer, read by gen_tpu.py)

Also writes test_vectors.py (10 sample images + expected digits).

After running this script, run gen_tpu.py to regenerate tpu_all_rtl.v.

Requirements:
    pip install torch torchvision pillow numpy

Run from anywhere:
    python "tpu 16x16/python/train_export.py"
"""

import os
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
IMG_SIZE   = 16         # downsample MNIST 28→16 px
HIDDEN     = 64         # L1 output neurons
CLASSES    = 10         # digits 0-9
EPOCHS     = 30
BATCH_SIZE = 256
LR         = 1e-3
SEED       = 42
_HERE  = os.path.dirname(os.path.abspath(__file__))   # tpu 16x16/python/
OUT_DIR = os.path.join(_HERE, "..")                    # tpu 16x16/

torch.manual_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────
# Dataset  (16×16 grayscale, pixel values 0-255)
# ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

print("Loading MNIST …")
train_ds = datasets.MNIST("./data", train=True,  download=True, transform=transform)
test_ds  = datasets.MNIST("./data", train=False, download=True, transform=transform)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_dl  = DataLoader(test_ds,  batch_size=1000, shuffle=False)

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IMG_SIZE * IMG_SIZE, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, CLASSES)

    def forward(self, x):
        x = x.view(x.size(0), -1)          # flatten 16×16 → 256
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = TinyMLP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
print(f"Training for {EPOCHS} epochs …")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for imgs, labels in train_dl:
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 5 == 0:
        model.eval()
        correct = 0
        with torch.no_grad():
            for imgs, labels in test_dl:
                preds   = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
        acc = correct / len(test_ds) * 100
        print(f"  Epoch {epoch+1:3d}  loss={total_loss/len(train_dl):.4f}  test_acc={acc:.1f}%")

model.eval()
correct = 0
with torch.no_grad():
    for imgs, labels in test_dl:
        preds   = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
float_acc = correct / len(test_ds) * 100
print(f"\nFloat accuracy: {float_acc:.1f}%")

# ─────────────────────────────────────────────
# INT8 Quantization (symmetric, per-tensor)
# ─────────────────────────────────────────────
def quantize_weights(W_float):
    """Symmetric per-tensor quantization → int8 (range -128..127)."""
    scale = float(W_float.abs().max()) / 127.0
    if scale == 0:
        scale = 1e-8
    W_int = np.clip(np.round(W_float.detach().numpy() / scale), -128, 127).astype(np.int8)
    return W_int, scale

def quantize_bias(b_float, w_scale, x_scale=1.0/255.0):
    """Bias quantized to INT32. combined scale = w_scale * x_scale."""
    combined = w_scale * x_scale
    b_int = np.clip(np.round(b_float.detach().numpy() / combined),
                    -(2**31), (2**31)-1).astype(np.int32)
    return b_int, combined

print("\nQuantizing weights …")
W1_f  = model.fc1.weight   # shape [64, 256]
b1_f  = model.fc1.bias     # shape [64]
W2_f  = model.fc2.weight   # shape [10, 64]
b2_f  = model.fc2.bias     # shape [10]

W1, w1_scale = quantize_weights(W1_f)
W2, w2_scale = quantize_weights(W2_f)

x_scale = 1.0 / 255.0
b1, _ = quantize_bias(b1_f, w1_scale, x_scale)

# Calibrate activation right-shift: find max raw L1 accumulation on test set,
# then pick smallest shift that brings it into [0, 127].
print("\nCalibrating L1 activation range ...")
_calib_ds = datasets.MNIST("./data", train=False, download=False,
    transform=transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Lambda(lambda img: np.array(img, dtype=np.uint8)),
    ]))
_max_raw = 0
for _img, _ in _calib_ds:
    _y1 = W1.astype(np.int32) @ _img.flatten().astype(np.int32) + b1
    _cur = int(_y1.max())
    if _cur > _max_raw:
        _max_raw = _cur

ACTV_SHIFT = max(0, math.ceil(math.log2(_max_raw / 127))) if _max_raw > 127 else 0
print(f"  Max raw L1 accumulation : {_max_raw}")
print(f"  Activation right-shift  : ACTV_SHIFT = {ACTV_SHIFT}")
with open(os.path.join(OUT_DIR, "actv_shift.txt"), "w") as _f:
    _f.write(str(ACTV_SHIFT) + "\n")

act1_scale = w1_scale * x_scale * (1 << ACTV_SHIFT)
b2, _ = quantize_bias(b2_f, w2_scale, act1_scale)

# ─────────────────────────────────────────────
# Integer forward pass (validation)
# ─────────────────────────────────────────────
def int_forward(pixels_uint8):
    """pixels_uint8: shape [256] uint8. Returns predicted digit."""
    x  = pixels_uint8.astype(np.int32)
    y1 = W1.astype(np.int32) @ x + b1.astype(np.int32)   # [64] int32
    a1 = np.clip(y1 >> ACTV_SHIFT, 0, 127).astype(np.int8)
    y2 = W2.astype(np.int32) @ a1.astype(np.int32) + b2.astype(np.int32)  # [10] int32
    return int(np.argmax(y2))

print("Validating integer forward pass …")
correct_int = 0
test_images_raw = []
test_labels_raw = []
test_ds_raw = datasets.MNIST("./data", train=False, download=False,
                              transform=transforms.Compose([
                                  transforms.Resize((IMG_SIZE, IMG_SIZE)),
                                  transforms.Lambda(lambda img: np.array(img, dtype=np.uint8)),
                              ]))
for img_np, label in test_ds_raw:
    pixels = img_np.flatten()               # [256] uint8
    pred   = int_forward(pixels)
    if pred == label:
        correct_int += 1
    test_images_raw.append(pixels)
    test_labels_raw.append(label)

int_acc = correct_int / len(test_ds_raw) * 100
print(f"INT8 accuracy: {int_acc:.1f}%  (float: {float_acc:.1f}%)")

# ─────────────────────────────────────────────
# Verilog ROM export helpers
# ─────────────────────────────────────────────
HEADER = """\
// {filename}
// AUTO-GENERATED by train_export.py — DO NOT EDIT
// Float accuracy: {float_acc:.1f}%   INT8 accuracy: {int_acc:.1f}%
"""

def write_weight_rom(path, module_name, addr_bits, data, comment):
    n = data.size
    lines = [HEADER.format(filename=os.path.basename(path),
                           float_acc=float_acc, int_acc=int_acc)]
    lines.append(f"// {comment}")
    lines.append(f"module {module_name} (")
    lines.append(f"    input  [{addr_bits-1}:0]        addr,")
    lines.append(f"    output reg signed [7:0] data")
    lines.append(f");")
    lines.append(f"    always @(*) begin")
    lines.append(f"        case (addr)")
    for i, v in enumerate(data.flatten()):
        lines.append(f"            {addr_bits}'d{i}: data = 8'sh{v & 0xFF:02X};")
    lines.append(f"            default: data = 8'sh00;")
    lines.append(f"        endcase")
    lines.append(f"    end")
    lines.append(f"endmodule")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Written: {path}  ({n} entries)")

def write_bias_rom(path, module_name, addr_bits, data, comment):
    n = data.size
    lines = [HEADER.format(filename=os.path.basename(path),
                           float_acc=float_acc, int_acc=int_acc)]
    lines.append(f"// {comment}")
    lines.append(f"module {module_name} (")
    lines.append(f"    input  [{addr_bits-1}:0]         addr,")
    lines.append(f"    output reg signed [31:0] data")
    lines.append(f");")
    lines.append(f"    always @(*) begin")
    lines.append(f"        case (addr)")
    for i, v in enumerate(data):
        lines.append(f"            {addr_bits}'d{i}: data = 32'sh{int(v) & 0xFFFFFFFF:08X};")
    lines.append(f"            default: data = 32'sh00000000;")
    lines.append(f"        endcase")
    lines.append(f"    end")
    lines.append(f"endmodule")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Written: {path}  ({n} entries)")

# ─────────────────────────────────────────────
# Write ROM files  (into tpu 16x16/)
# ─────────────────────────────────────────────
print(f"\nExporting Verilog ROMs to {OUT_DIR}/ …")
os.makedirs(OUT_DIR, exist_ok=True)

write_weight_rom(
    os.path.join(OUT_DIR, "weight_rom_l1.v"),
    "weight_rom_l1", 14, W1,
    "Layer-1 weights: 64 neurons x 256 inputs = 16384 INT8 values"
)
write_weight_rom(
    os.path.join(OUT_DIR, "weight_rom_l2.v"),
    "weight_rom_l2", 10, W2,
    "Layer-2 weights: 10 neurons x 64 inputs = 640 INT8 values"
)
write_bias_rom(
    os.path.join(OUT_DIR, "bias_rom_l1.v"),
    "bias_rom_l1", 6, b1,
    "Layer-1 biases: 64 INT32 values"
)
write_bias_rom(
    os.path.join(OUT_DIR, "bias_rom_l2.v"),
    "bias_rom_l2", 4, b2,
    "Layer-2 biases: 10 INT32 values"
)

# ─────────────────────────────────────────────
# Write test vectors for simulation testbench
# ─────────────────────────────────────────────
TV_PATH = os.path.join(_HERE, "test_vectors.py")
print(f"\nExporting test vectors to {TV_PATH} …")

vectors = {}
for pixels, label in zip(test_images_raw, test_labels_raw):
    if label not in vectors and int_forward(pixels) == label:
        vectors[label] = pixels.tolist()
    if len(vectors) == 10:
        break

with open(TV_PATH, "w") as f:
    f.write("# AUTO-GENERATED by train_export.py — test vectors for tb_nn_top.v\n")
    f.write("# Each entry: (expected_digit, [256 pixel bytes 0-255])\n")
    f.write("TEST_VECTORS = [\n")
    for digit in range(10):
        pix = vectors.get(digit, [0]*256)
        f.write(f"    ({digit}, {pix}),\n")
    f.write("]\n")
print(f"  Written: {TV_PATH}")

print(f"""
┌──────────────────────────────────────────────────────┐
│  Export complete                                      │
│  Float accuracy : {float_acc:5.1f}%                          │
│  INT8  accuracy : {int_acc:5.1f}%                          │
│                                                       │
│  Files written (tpu 16x16/):                          │
│    weight_rom_l1.v   (16384 x INT8)                   │
│    weight_rom_l2.v   (  640 x INT8)                   │
│    bias_rom_l1.v     (   64 x INT32)                  │
│    bias_rom_l2.v     (   10 x INT32)                  │
│    actv_shift.txt    (ACTV_SHIFT for gen_tpu.py)      │
│    python/test_vectors.py                             │
│                                                       │
│  Next step: python "tpu 16x16/gen_tpu.py"             │
└──────────────────────────────────────────────────────┘
""")
