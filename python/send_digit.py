"""
send_digit.py
=============
Send a digit image to the DE2-115 FPGA over UART and display the prediction.

The FPGA expects exactly 256 raw bytes (16x16 grayscale, row-major, 0-255 each).
After sending, the predicted digit appears on the HEX0 7-segment display.

Usage examples:
    # Send a PNG/JPEG image file
    python send_digit.py --port COM3 --image digit7.png

    # Send a specific MNIST test sample (requires torchvision)
    python send_digit.py --port COM3 --mnist 42

    # Send a sample from test_vectors.py (no extra packages needed)
    python send_digit.py --port COM3 --vector 7

    # List available serial ports
    python send_digit.py --list-ports

Requirements:
    pip install pyserial pillow
    pip install torchvision   (only for --mnist option)
"""

import argparse
import sys
import time

# ─────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Send digit image to FPGA over UART")
group  = parser.add_mutually_exclusive_group()
group.add_argument("--image",   metavar="PATH",  help="Image file to classify")
group.add_argument("--mnist",   metavar="INDEX", type=int, help="MNIST test-set index (0-9999)")
group.add_argument("--vector",  metavar="DIGIT", type=int, choices=range(10),
                   help="Use built-in test vector for digit 0-9")
parser.add_argument("--port",   metavar="PORT",  default=None,
                    help="Serial port, e.g. COM3 or /dev/ttyUSB0")
parser.add_argument("--baud",   type=int, default=115200, help="Baud rate (default 115200)")
parser.add_argument("--list-ports", action="store_true", help="List available serial ports and exit")
parser.add_argument("--no-send",    action="store_true", help="Dry-run: show image but do not send")
args = parser.parse_args()

# ─────────────────────────────────────────────
# List ports helper
# ─────────────────────────────────────────────
if args.list_ports:
    try:
        import serial.tools.list_ports
        ports = list(serial.tools.list_ports.comports())
        if not ports:
            print("No serial ports found.")
        else:
            print("Available serial ports:")
            for p in ports:
                print(f"  {p.device:12s}  {p.description}")
    except ImportError:
        print("pyserial not installed. Run: pip install pyserial")
    sys.exit(0)

# ─────────────────────────────────────────────
# Load image as 16×16 uint8 array
# ─────────────────────────────────────────────
IMG_SIZE = 16

def load_from_file(path):
    from PIL import Image
    import numpy as np

    img = Image.open(path).convert("L")

    # Invert: black-on-white (Paint/camera) → white-on-black (MNIST format)
    px = 255 - np.array(img, dtype=np.uint8)

    # Crop to content
    rows = np.any(px > 20, axis=1)
    cols = np.any(px > 20, axis=0)
    if rows.any() and cols.any():
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        px = px[r0:r1+1, c0:c1+1]

    # Scale longest side to 12px preserving aspect ratio.
    # Mirrors MNIST: digit normalised to 20x20 inside 28x28 → ~12px after 28→16 resize.
    # A thin '1' stays thin (not squished wide); a tall '7' keeps its height.
    h, w = px.shape
    scale = 12.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    scaled = np.array(
        Image.fromarray(px).resize((nw, nh), Image.BILINEAR), dtype=np.uint8
    )

    # Centre by center-of-mass — matches MNIST centering exactly
    total = int(scaled.sum())
    if total > 0:
        cy = float(np.average(np.arange(nh), weights=scaled.sum(axis=1)))
        cx = float(np.average(np.arange(nw), weights=scaled.sum(axis=0)))
    else:
        cy, cx = nh / 2.0, nw / 2.0
    y0 = int(round(IMG_SIZE / 2.0 - cy))
    x0 = int(round(IMG_SIZE / 2.0 - cx))
    y0 = max(0, min(y0, IMG_SIZE - nh))
    x0 = max(0, min(x0, IMG_SIZE - nw))
    out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    out[y0:y0+nh, x0:x0+nw] = scaled
    return out.flatten()

def load_from_mnist(index):
    from torchvision import datasets, transforms
    import numpy as np
    ds = datasets.MNIST("./data", train=False, download=True,
                         transform=transforms.Compose([
                             transforms.Resize((IMG_SIZE, IMG_SIZE)),
                             transforms.Lambda(lambda img: np.array(img, dtype=np.uint8)),
                         ]))
    pixels, label = ds[index]
    print(f"  MNIST index {index}: true label = {label}")
    return pixels.flatten()

def load_from_vector(digit):
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        from test_vectors import TEST_VECTORS
    except ImportError:
        print("ERROR: test_vectors.py not found.")
        print("       Run python train_export.py first to generate it.")
        sys.exit(1)
    for d, pix in TEST_VECTORS:
        if d == digit:
            import numpy as np
            return np.array(pix, dtype=np.uint8)
    print(f"ERROR: No vector found for digit {digit}")
    sys.exit(1)

# ─────────────────────────────────────────────
# Load pixels
# ─────────────────────────────────────────────
import numpy as np

if args.image is not None:
    pixels = load_from_file(args.image)
elif args.mnist is not None:
    pixels = load_from_mnist(args.mnist)
elif args.vector is not None:
    pixels = load_from_vector(args.vector)
else:
    # Default: load digit 0 test vector
    print("No input specified. Using built-in test vector for digit 0.")
    pixels = load_from_vector(0)

assert pixels.shape == (256,), f"Expected 256 pixels, got {pixels.shape}"
pixels = pixels.astype(np.uint8)

# ─────────────────────────────────────────────
# ASCII art preview
# ─────────────────────────────────────────────
SHADES = " .:-=+*#%@"

def ascii_preview(px):
    print("  ┌" + "─" * 32 + "┐")
    for row in range(IMG_SIZE):
        line = "  │"
        for col in range(IMG_SIZE):
            v = int(px[row * IMG_SIZE + col])
            c = SHADES[v * (len(SHADES) - 1) // 255]
            line += c * 2
        line += "│"
        print(line)
    print("  └" + "─" * 32 + "┘")

print("\nImage preview (16×16):")
ascii_preview(pixels)
print(f"\nPixel bytes (hex): {' '.join(f'{b:02X}' for b in pixels)}\n")

# ─────────────────────────────────────────────
# Send over UART
# ─────────────────────────────────────────────
if args.no_send:
    print("--no-send specified, skipping UART transmission.")
    sys.exit(0)

if args.port is None:
    print("ERROR: --port is required to send data.")
    print("       Use --list-ports to see available ports, or --no-send for a dry run.")
    sys.exit(1)

try:
    import serial
except ImportError:
    print("ERROR: pyserial not installed. Run: pip install pyserial")
    sys.exit(1)

print(f"Opening {args.port} at {args.baud} baud …")
try:
    ser = serial.Serial(args.port, args.baud, timeout=1)
except serial.SerialException as e:
    print(f"ERROR: Could not open port: {e}")
    sys.exit(1)

# Brief settle time after open
time.sleep(0.1)

print(f"Sending 256 bytes ...")
ser.write(bytes(pixels))
ser.flush()

# Inference on the FPGA takes ~24 µs; USB-UART latency dominates (~1 ms)
time.sleep(0.05)

print("Done. Check HEX0 on the DE2-115 board for the predicted digit.")
print("  LEDR[17:16] = 11  → inference complete")
print("  LEDR[3:0]         → predicted digit in binary")

ser.close()
