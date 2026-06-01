# TPU 16×16 — MNIST Digit Classifier on FPGA

A fully pipelined, INT8-quantised **Tensor Processing Unit** implemented on a Cyclone II FPGA (Terasic DE2 board). The hardware classifies handwritten digits (0–9) from a 16×16 image sent over UART in **~470 clock cycles ≈ 9.4 µs** of pure compute time.

---

## Table of Contents

1. [What is a TPU?](#1-what-is-a-tpu)
2. [Neural Network Architecture](#2-neural-network-architecture)
3. [Quantization — from Float to INT8](#3-quantization--from-float-to-int8)
4. [Hardware Architecture — The Systolic Array](#4-hardware-architecture--the-systolic-array)
5. [Data Flow End-to-End](#5-data-flow-end-to-end)
6. [FSM — Controller State Machine](#6-fsm--controller-state-machine)
7. [Timing Analysis](#7-timing-analysis)
8. [Module Reference](#8-module-reference)
9. [File Structure](#9-file-structure)
10. [How to Build and Run](#10-how-to-build-and-run)
11. [VGA Display Variant](#11-vga-display-variant)
12. [Accuracy Summary](#accuracy-summary)
13. [Dependencies](#dependencies)
14. [License](#license)

---

## Public Repository Contents

This folder is intended to be pushed as a self-contained public project. The final source set is:

- Root RTL, ROM, Quartus, simulation, and documentation files in the project root
- Host-side scripts and sample vectors in `python/`
- Final VGA build files in `VGA/`

Downloaded MNIST data, Python caches, Quartus build output, and ModelSim working files are intentionally excluded by `.gitignore`.

### Deployment target

| Item | Value |
|------|-------|
| Board | Terasic DE2 |
| FPGA | Cyclone II `EP2C35F672C6N` |
| Clock | `CLOCK_50`, 50 MHz |
| Reset | `KEY[3]`, active low |
| UART input | `UART_RXD`, 115200 baud, 8N1 |
| Main top entity | `nn_top` |
| Main Quartus file | `nn_top_tpu.qsf` |
| VGA top entity | `nn_top_vga` |
| VGA Quartus file | `VGA/nn_top_vga.qsf` |
| Host input frame | 256 bytes, 16×16 grayscale, row-major |
| Main output | `HEX0` predicted digit, `HEX1` done marker, `LEDR` status |
| VGA output | 640×480 VGA display plus `LEDR` status |

---

## 1. What is a TPU?

A **Tensor Processing Unit** is a chip designed specifically to accelerate matrix-multiply operations — the dominant operation in neural networks. Instead of a general CPU fetching and executing one instruction at a time, a TPU streams data through an array of **multiply-accumulate (MAC) cells** that all operate in parallel.

This implementation uses a **1-D weight-stationary systolic array**:

```
                  pixel stream →
  ┌──────┐   ┌──────┐   ┌──────┐         ┌──────┐
  │ MAC  │──▶│ MAC  │──▶│ MAC  │── ... ──▶│ MAC  │
  │  r0  │   │  r1  │   │  r2  │         │ r63  │
  └──────┘   └──────┘   └──────┘         └──────┘
   W[0,*]     W[1,*]     W[2,*]           W[63,*]
  (fixed)    (fixed)    (fixed)           (fixed)
```

- **Weights are stationary** — each MAC cell holds one row of the weight matrix permanently in ROM.
- **Data (pixels) flows left-to-right** — each pixel ripples through all 64 cells, arriving one cycle later at each successive cell.
- Every clock cycle, every MAC cell performs one multiply-add simultaneously → **64 MACs per cycle**.

---

## 2. Neural Network Architecture

The network is a **2-layer MLP (Multi-Layer Perceptron)** trained on 16×16 downscaled MNIST:

```
Input         Layer 1 (L1)             Layer 2 (L2)         Output
─────         ────────────             ────────────         ──────

16×16          64 neurons              10 neurons
image          (hidden)                (logits)

[256]  ──W1──▶ [64]  ──ReLU──▶ [64]  ──W2──▶ [10]  ──argmax──▶ digit (0-9)
uint8   +b1   int32   +shift    int8   +b2    int32
```

### Layer dimensions

| Layer | Weight matrix | Bias | Input type | Output type |
|-------|--------------|------|-----------|-------------|
| L1 | W1 [64 × 256] INT8 | b1 [64] INT32 | uint8 (0–255) | int32 accumulator |
| L2 | W2 [10 × 64]  INT8 | b2 [10] INT32 | int8  (0–127) | int32 accumulator |

### Why 16×16?

The original MNIST images are 28×28. Downscaling to 16×16 reduces the input from 784 to **256 pixels**, which:
- Cuts L1 weight ROM size from 50 KB → 16 KB
- Reduces inference cycles by 3× (256 vs 784 MACs per neuron)
- Still achieves **~97% test accuracy** after INT8 quantization

---

## 3. Quantization — from Float to INT8

Running floating-point arithmetic on an FPGA is expensive in area and slow. Instead, all weights are **quantized to 8-bit integers** before synthesis.

### Weight quantization (symmetric, per-tensor)

```
scale = max(|W_float|) / 127.0
W_int = clip(round(W_float / scale), -128, 127)  →  INT8
```

A single scale factor per layer. No zero-point needed (symmetric around 0).

### Bias quantization

The bias must be in the same numerical domain as the accumulator:

```
combined_scale = w_scale × x_scale          where x_scale = 1/255
b_int = round(b_float / combined_scale)     →  INT32
```

### Activation right-shift (ACTV_SHIFT)

After L1, the raw accumulator values are INT32 and much larger than INT8 range. We calibrate a right-shift on the full test set:

```
max_raw = max(W1_int @ img_uint8 + b1_int)   over all 10,000 test images
ACTV_SHIFT = ceil(log2(max_raw / 127))
```

Current value: **ACTV_SHIFT = 11** (stored in `actv_shift.txt`)

```
a1 = clip(y1 >> 11, 0, 127)   →  INT8 activations fed to L2
```

### Integer forward pass (matches hardware exactly)

```python
x  = pixels.astype(int32)                         # 256 uint8 values
y1 = W1 @ x + b1                                  # [64] int32
a1 = clip(y1 >> ACTV_SHIFT, 0, 127).astype(int8)  # ReLU + scale
y2 = W2 @ a1 + b2                                 # [10] int32
result = argmax(y2)                                # predicted digit
```

---

## 4. Hardware Architecture — The Systolic Array

### MAC Cell (`tpu_mac_cell`)

The fundamental building block. Each cell holds one **row** of the weight matrix:

```
              flush ──────────────────────────────────┐
              valid_in ────────────────────────────┐  │
              pixel_in [7:0] ────────────────┐     │  │
                                             ▼     ▼  ▼
  weight[7:0] ──signed──▶ ┌─────────────────────────────┐
  (from ROM)               │  accum += weight × pixel    │
                           │  step_cnt++                 │
                           │  pixel_out = pixel_in (d1)  │ ──▶ pixel_out (to next cell)
                           │  valid_out = valid_in (d1)  │ ──▶ valid_out
                           └─────────────────────────────┘
                                       │
                                       ▼
                                  accum [31:0]   (INT32 partial sum)
```

- On each valid clock: `accum += weight × pixel` (signed 8×8 → 32-bit)
- The pixel and valid flag are **forwarded one cycle** to the next cell in the chain
- `flush` resets accum and step_cnt to zero (start of new inference)

### Layer 1 Array (`tpu_array_l1`) — 64 cells

```
pixel_in ──▶ MAC[r0] ──▶ MAC[r1] ──▶ MAC[r2] ──▶ ... ──▶ MAC[r63]
              │            │            │                     │
           W1[0,*]      W1[1,*]     W1[2,*]              W1[63,*]
              │            │            │                     │
           accum[0]     accum[1]    accum[2]             accum[63]
              └────────────┴────────────┴─────────────────────┘
                                    ▼
                            accum_flat [2047:0]   (64 × 32-bit)
```

**Wave propagation:** pixel 0 reaches cell 0 on cycle 1, cell 1 on cycle 2, ..., cell 63 on cycle 64. The accumulator at cell `r` sums pixel[t] × W1[r, t] for all t = 0..255. After all 256 pixels have been fed (plus 63 drain cycles), cell 63's accumulator holds the complete dot product for neuron 63.

### Layer 2 Array (`tpu_array_l2`) — 10 cells

Same structure, but 10 cells and 64 activations as inputs:

```
act_in ──▶ MAC[r0] ──▶ ... ──▶ MAC[r9]
            │                     │
         W2[0,*]              W2[9,*]
            │                     │
         accum[0]            accum[9]
```

### Weight ROMs

Instead of one large ROM, each MAC cell gets its **own dedicated row ROM**:

```
weight_rom_l1_r0   : addr [7:0] → 256 entries × INT8   (row 0 of W1)
weight_rom_l1_r1   : addr [7:0] → 256 entries × INT8   (row 1 of W1)
   ...
weight_rom_l1_r63  : addr [7:0] → 256 entries × INT8   (row 63 of W1)

weight_rom_l2_r0   : addr [5:0] → 64 entries × INT8    (row 0 of W2)
   ...
weight_rom_l2_r9   : addr [5:0] → 64 entries × INT8    (row 9 of W2)
```

The MAC cell's `step_cnt` is used as the ROM address — as pixel `t` arrives, the cell automatically reads `W[row, t]` from its ROM. No address bus needed; address comes free from the pipeline.

---

## 5. Data Flow End-to-End

```
  PC                    FPGA
  ──                    ────
  │                      │
  │  UART 115200 baud    │
  │  256 bytes (16×16)   │
  │─────────────────────▶│ uart_rx
  │                      │   ↓ byte_count 0→255
  │                      │   ↓ rx_valid pulses
  │                      │ nn_controller
  │                      │   ↓ img_buf [2047:0]
  │                      │   ↓ fc_start
  │                      │
  │                      ├─── Layer 1 ───────────────────────┐
  │                      │  tpu_fc_engine                     │
  │                      │    FLUSH: clear all 64 accums      │
  │                      │    FEED:  stream 256 pixels        │  384 cycles
  │                      │    DRAIN: wait 63 cycles           │
  │                      │    BIAS:  add b1 to each accum     │
  │                      │                   ↓ out_flat       │
  │                      ├────────────────────────────────────┘
  │                      │
  │                      │  relu64
  │                      │    out = clip(in >> 11, 0, 127)
  │                      │                   ↓ relu_out [511:0]
  │                      │
  │                      ├─── Layer 2 ───────────────────────┐
  │                      │  tpu_fc_engine (reused)            │
  │                      │    FLUSH: clear all 10 accums      │
  │                      │    FEED:  stream 64 activations    │   84 cycles
  │                      │    DRAIN: wait 9 cycles            │
  │                      │    BIAS:  add b2 to each accum     │
  │                      │                   ↓ out_flat       │
  │                      ├────────────────────────────────────┘
  │                      │
  │                      │  argmax10
  │                      │    find max of 10 int32 scores
  │                      │                   ↓ digit [3:0]
  │                      │
  │                      │  HEX0 display / VGA screen
  │◀ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─│  LEDR[17:16] = done
```

### Image preprocessing (Python side)

Before sending, `send_digit.py` preprocesses the image to match the MNIST training distribution:

```
Raw image (any size, black digit on white)
       ↓
1. Invert colours  (white digit on black, MNIST format)
       ↓
2. Crop to content bounding box
       ↓
3. Scale longest dimension to 12 px (preserving aspect ratio)
       │  Why 12? MNIST normalises digits to ~20px inside 28px frame.
       │  After 28→16 resize: 20 × (16/28) ≈ 11.4 px ≈ 12 px.
       ↓
4. Centre by centre-of-mass in 16×16 canvas
       │  Matches MNIST's centre-of-mass placement, not bounding-box centre.
       ↓
5. Send 256 bytes over UART (row-major, uint8)
```

---

## 6. FSM — Controller State Machine

### nn_controller states

```
        ┌──────────────────────────────────────────────────────────────────┐
        │                                                                  │
        ▼          rx_valid                                                │
      S_IDLE ──────────────────▶ S_RECV ──── 256 bytes ──▶ S_START_L1     │
        ▲                          │                            │          │
        │                          │ (waiting)                  │ fc_start │
        │                          ▼                            ▼          │
        │                        (loop)                    S_INFER_L1      │
        │                                                       │          │
        │                                               fc_layer_done      │
        │                                                       ▼          │
        │                                                   S_RELU         │
        │                                                       │          │
        │                                               fc_start (L2)      │
        │                                                       ▼          │
        │                                                  S_INFER_L2      │
        │                                                       │          │
        │                                               fc_layer_done      │
        │                                                       ▼          │
        │                                                  S_ARGMAX        │
        │                                                       │          │
        │                         rx_valid                      ▼          │
        │                  ┌────────────────────────────────  S_SHOW       │
        └──────────────────┘                                   │           │
                                                               └───────────┘
```

### led_status encoding

| State | LEDR[17:16] | Meaning |
|-------|------------|---------|
| IDLE / RECV | `00` | Waiting / receiving bytes |
| START_L1, INFER_L1 | `01` | Layer 1 running |
| RELU, INFER_L2 | `10` | Layer 2 running |
| ARGMAX, SHOW | `11` | Inference complete |

### tpu_fc_engine states (per layer)

```
  S_IDLE ──start──▶ S_FLUSH ──▶ S_FEED ──(n_in done)──▶ S_DRAIN ──▶ S_BIAS ──▶ S_DONE
                      (1 cy)    (256 cy)     (L1)          (63 cy)   (64 cy)      (1 cy)
                                (64 cy)      (L2)           (9 cy)   (10 cy)
```

- **FLUSH**: assert `arr_flush` for 1 cycle, clearing all MAC accumulators
- **FEED**: stream each pixel/activation one per cycle; MAC cells accumulate
- **DRAIN**: wait for the last pixel to ripple through all cells (pipeline fill delay = number of cells - 1)
- **BIAS**: write-back phase; reads bias ROM and adds to each accumulator sequentially

---

## 7. Timing Analysis

### Cycle counts

```
Layer 1 (256 inputs, 64 neurons):
  FLUSH   :   1 cycle
  FEED    : 256 cycles   (all 256 pixels streamed)
  DRAIN   :  63 cycles   (last pixel reaches cell 63 → 64-1 drain cycles)
  BIAS    :  64 cycles   (one bias add per neuron)
  ─────────────────────
  L1 total: 384 cycles

Layer 2 (64 inputs, 10 neurons):
  FLUSH   :   1 cycle
  FEED    :  64 cycles
  DRAIN   :   9 cycles   (10-1 drain cycles)
  BIAS    :  10 cycles
  ─────────────────────
  L2 total:  84 cycles

Total inference: 384 + 84 = 468 cycles
At 50 MHz (20 ns/cycle): 468 × 20 ns = 9.36 µs
```

### UART reception time

```
256 bytes × 10 bits/byte (1 start + 8 data + 1 stop) = 2560 bits
At 115200 baud: 2560 / 115200 ≈ 22.2 ms

UART dominates. Pure compute = 9.36 µs = 0.042% of total time.
```

### Wave propagation diagram (simplified, 4 cells shown)

```
Cycle:  1    2    3    4    5    6    7
        │    │    │    │    │    │    │
cell 0: p0   p1   p2   p3   p4  ...
cell 1: ─    p0   p1   p2   p3  ...
cell 2: ─    ─    p0   p1   p2  ...
cell 3: ─    ─    ─    p0   p1  ...

After feeding all N pixels, the last pixel is still propagating.
Need N-1 additional drain cycles before all cells have seen all pixels.
```

---

## 8. Module Reference

### ROM modules (auto-generated)

| Module | File | Description |
|--------|------|-------------|
| `weight_rom_l1_r0..r63` | `tpu_all_rtl.v` | L1 weight rows, 256×INT8 each, addr [7:0] |
| `weight_rom_l2_r0..r9` | `tpu_all_rtl.v` | L2 weight rows, 64×INT8 each, addr [5:0] |
| `bias_rom_l1` | `tpu_all_rtl.v` | 64 INT32 biases, addr [5:0] |
| `bias_rom_l2` | `tpu_all_rtl.v` | 10 INT32 biases, addr [3:0] |

### Compute modules

| Module | Description |
|--------|-------------|
| `tpu_mac_cell` | Single MAC unit: accumulates `weight × pixel`, passes pixel downstream |
| `tpu_array_l1` | Chain of 64 MAC cells for Layer 1 |
| `tpu_array_l2` | Chain of 10 MAC cells for Layer 2 |
| `tpu_fc_engine` | FSM driving both arrays; handles FLUSH/FEED/DRAIN/BIAS |
| `relu64` | Applies `>> ACTV_SHIFT`, clamps to [0,127]; INT32 → INT8 ×64 |
| `argmax10` | Combinational: finds which of 10 INT32 scores is largest |

### I/O modules

| Module | Description |
|--------|-------------|
| `uart_rx` | 8N1 UART receiver, 115200 baud, 50 MHz clock (CLKS_PER_BIT=434), counts 256 bytes |
| `hex_decoder` | 4-bit digit → 7-segment active-low encoding |
| `nn_controller` | Top-level FSM: buffers 256 bytes, sequences L1/L2/argmax |
| `nn_top` | Board-level wrapper; CLOCK_50, KEY[3] reset, UART_RXD, LEDR, HEX0-7 |

### Bus widths

```
img_buf / fc_act_in_flat  [2047:0]  = 256 pixels × 8 bits   (L1 input)
fc_out_flat               [2047:0]  = 64 neurons × 32 bits  (L1 raw output)
relu_out_flat              [511:0]  = 64 neurons × 8 bits   (L1 post-ReLU)
argmax input               [511:0]  = only bits [319:0] used (10 × 32 bits)
```

---

## 9. File Structure

```
.
│
├── README.md              Main project documentation
├── LICENSE                MIT license
├── requirements.txt       Python dependencies for training and UART tools
├── .gitignore             Ignores local datasets, caches, and build output
│
├── tpu_all_rtl.v          Main Verilog — all 90 modules in one file
│                          (hex_decoder, 64+10 weight ROMs, bias ROMs,
│                           uart_rx, relu64, argmax10, tpu_mac_cell,
│                           tpu_array_l1/l2, tpu_fc_engine,
│                           nn_controller, nn_top)
│
├── nn_top_tpu.qsf         Quartus project file
│                          Device: Cyclone II EP2C35F672C6N (DE2 board)
│                          Top entity: nn_top
│
├── actv_shift.txt         Single integer: ACTV_SHIFT = 11
│                          Used by gen_tpu.py to embed correct shift value
│
├── gen_tpu.py             Regenerates tpu_all_rtl.v from individual ROMs
│                          Run after train_export.py if you retrain the model
│
├── tb_tpu_smoke.v         Local ModelSim smoke testbench
├── simulate_tpu.do        ModelSim script for the smoke simulation
│
├── weight_rom_l1.v        Flat weight ROM (all 64 rows, addr [13:0])
│                          Used by gen_tpu.py as source, not directly in synth
├── weight_rom_l2.v        Flat weight ROM (all 10 rows, addr [9:0])
├── bias_rom_l1.v          64 INT32 biases
├── bias_rom_l2.v          10 INT32 biases
│
├── python/
│   ├── train_export.py    Train MLP on MNIST 16×16, quantize, export ROMs
│   ├── send_digit.py      Preprocess image and send over UART to FPGA
│   ├── test_vectors.py    Auto-generated: 10 reference images (one per digit)
│   └── data/MNIST/        Local MNIST download, ignored by git
│
└── VGA/
    ├── tpu_vga_rtl.v      VGA variant — same TPU + vga_sync + vga_render
    └── nn_top_vga.qsf     Quartus project for VGA variant
```

---

## 10. How to Build and Run

### Step 0 — Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 1 — Train and export weights (first time or after model changes)

```bash
python python/train_export.py
```

This:
- Downloads MNIST if needed
- Trains the MLP for 30 epochs (~97% float accuracy)
- Quantizes to INT8 with calibrated ACTV_SHIFT
- Writes `weight_rom_l1.v`, `weight_rom_l2.v`, `bias_rom_l1.v`, `bias_rom_l2.v`, `actv_shift.txt`
- Writes `python/test_vectors.py`

### Step 2 — Regenerate the single-file RTL

```bash
python gen_tpu.py
```

Reads the four ROM files + actv_shift.txt and regenerates `tpu_all_rtl.v` with the new weights and ACTV_SHIFT baked in.

### Step 3 — Run the local RTL smoke simulation

```bash
vsim -c -do simulate_tpu.do
```

This compiles `tpu_all_rtl.v` with `tb_tpu_smoke.v`, sends one blank 16×16 UART frame, and checks that the top-level design reaches the done state.

### Step 4 — Synthesize in Quartus

1. Open Quartus → File → New Project Wizard
2. Set project directory to this repo folder
3. Top-level entity: `nn_top`
4. Finish wizard, then: Assignments → Import Assignments → `nn_top_tpu.qsf`
5. Processing → Start Compilation

### Step 5 — Program the board

Connect DE2 board via USB-Blaster, then use Programmer to download the `.sof` file.

### Step 6 — Send a digit

```bash
# Dry run — preview without sending
python python/send_digit.py --no-send --vector 7

# Send a built-in test vector (0–9)
python python/send_digit.py --port COM3 --vector 7

# Send your own image (PNG/JPEG)
python python/send_digit.py --port COM3 --image mydigit.png

# Send an MNIST test sample by index
python python/send_digit.py --port COM3 --mnist 42

# List available ports
python python/send_digit.py --list-ports
```

### Board indicators

| Indicator | Meaning |
|-----------|---------|
| `LEDR[7:0]` | UART byte counter (0 → 255 as image arrives) |
| `LEDR[16]` | High when Layer 1 or 2 is running |
| `LEDR[17]` | High when inference is complete |
| `HEX0` | Predicted digit (0–9) |
| `HEX1` | Shows `d` when done |

### Drawing your own digits

For best accuracy, draw digits:
- **White/black background** is fine — the script inverts automatically
- **Fill ~50–70% of the canvas height** — oversized margins hurt accuracy
- **Single clean stroke** — avoid serifs or italic styles
- The script crops, scales to 12 px longest side, and centres by centre-of-mass

---

## 11. VGA Display Variant

Located in `VGA/`. Same TPU engine, different output.

```
VGA screen layout (640×480):

  ┌──────────────────────────────────────────────┐  y=0
  │           header strip (dark blue)           │  y=40
  ├──────────────────────────────────────────────┤
  │                                              │
  │  ┌──────────────────────────────────────┐    │  y=50
  │  │  ░░░░░░░░░░░░▓▓▓▓▓▓▓▓░░░░░░░░░░░░   │    │
  │  │  loading bar (fills blue→cyan→green) │    │  y=90
  │  └──────────────────────────────────────┘    │
  │                                              │
  │            ┌──────────────────┐              │  y=130
  │            │  ▄▄▄▄▄▄▄▄▄▄▄▄  │              │
  │            │ █            █  │              │
  │            │ █            █  │              │
  │            │  ▄▄▄▄▄▄▄▄▄▄▄▄  │  7-seg digit │
  │            │ █            █  │              │
  │            │ █            █  │              │
  │            │  ▄▄▄▄▄▄▄▄▄▄▄▄  │              │  y=350
  │            └──────────────────┘              │
  │                                              │
  │              [ 9 ] . [ 3 ]  µs              │  y=388
  │                                              │  y=438
  └──────────────────────────────────────────────┘  y=480
```

### LED progress bar (LEDR[15:8])

```
Receiving bytes:  LEDR[15:8] = 0b00000000
Layer 1 running:  LEDR[15:8] = 0b00001111  (4 LEDs)
Layer 2 running:  LEDR[15:8] = 0b00111111  (6 LEDs)
Done:             LEDR[15:8] = 0b11111111  (all 8 LEDs)
```

### Time display

Shows `X.X µs` (e.g. `9.3`) in small 7-segment digits at screen bottom. Computed as:

```
time_x10 = cycle_count / 5    (units: 0.1 µs, since 1 cycle = 20 ns)
integer µs  = time_x10 / 10
decimal µs  = time_x10 % 10
```

### Building the VGA variant

Follow the same steps as above, but:
- Project directory: `VGA/`
- Top entity: `nn_top_vga`
- Import: `nn_top_vga.qsf`
- Source: `tpu_vga_rtl.v`

---

## Accuracy Summary

| Model | Test accuracy |
|-------|--------------|
| Float MLP (16×16 MNIST) | ~97.5% |
| INT8 quantized (hardware-exact) | ~97.0% |

The ~0.5% gap from INT8 quantization is negligible for a demonstration system.

---

## Dependencies

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.8+ | Training and image sending |
| PyTorch + torchvision | any | MNIST training |
| NumPy | any | Quantization math |
| Pillow | any | Image loading/resizing |
| pyserial | any | UART communication |
| Quartus Prime | 13.x+ | FPGA synthesis (Cyclone II) |
| ModelSim | any | RTL simulation |

Install the Python packages with:

```bash
python -m pip install -r requirements.txt
```

---

## License

This project is released under the MIT License. See `LICENSE` for the full text.
