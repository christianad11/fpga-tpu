import re, os

# Can be run from any directory.
# Requires python/train_export.py to have been run first.
_HERE   = os.path.dirname(os.path.abspath(__file__))   # tpu 16x16/
ROM_DIR = _HERE                                        # ROMs live in tpu 16x16/
DST     = os.path.join(_HERE, "tpu_all_rtl.v")

# Keep this folder self-contained for public release. The generator only needs
# small support modules such as hex_decoder and argmax10; the checked-in
# tpu_all_rtl.v already contains those modules and is used as the local source.
MISC_SRC = DST

with open(MISC_SRC, encoding="utf-8") as f:
    misc_src = f.read()

def _read_rom(name):
    path = os.path.join(ROM_DIR, name)
    with open(path, encoding="utf-8") as f:
        return f.read()

w1_src      = _read_rom("weight_rom_l1.v")
w2_src      = _read_rom("weight_rom_l2.v")
bias_l1_src = _read_rom("bias_rom_l1.v")
bias_l2_src = _read_rom("bias_rom_l2.v")

def extract_module(text, name):
    pat = r"(module\s+" + re.escape(name) + r"\b.*?endmodule)"
    m = re.search(pat, text, re.DOTALL)
    return m.group(1) if m else ""

def parse_flat_rom(text, mod_name, n):
    mod = extract_module(text, mod_name)
    vals = [0]*n
    for line in mod.split('\n'):
        m = re.search(r"'d(\d+):\s*data\s*=\s*\d+'sh([0-9A-Fa-f]+)", line)
        if m:
            i, v = int(m.group(1)), int(m.group(2), 16)
            if v >= 0x80: v -= 0x100
            vals[i] = v
    return vals

# 16x16: W1[64 rows x 256 cols], W2[10 rows x 64 cols]
w1 = parse_flat_rom(w1_src, "weight_rom_l1", 16384)
w2 = parse_flat_rom(w2_src, "weight_rom_l2", 640)

_w1_entries = sum(1 for ln in w1_src.split('\n') if re.search(r"'d\d+:\s*data\s*=\s*\d+'sh", ln))
if _w1_entries < 16384:
    raise SystemExit("ERROR: weight_rom_l1.v has %d entries (need 16384). Re-run train_export.py first." % _w1_entries)

# ACTV_SHIFT written by train_export.py to tpu 16x16/actv_shift.txt
_actv_path = os.path.join(ROM_DIR, "actv_shift.txt")
if os.path.exists(_actv_path):
    with open(_actv_path) as _f:
        ACTV_SHIFT = int(_f.read().strip())
else:
    ACTV_SHIFT = 12  # fallback if train_export.py hasn't been run

# --- Per-row weight ROMs -------------------------------------------------------

def gen_w1_row(row):
    L = [
        "module weight_rom_l1_r%d (" % row,
        "    input  [7:0]          addr,",
        "    output reg signed [7:0] data",
        ");",
        "    always @(*) begin",
        "        case (addr)",
    ]
    for col in range(256):
        v = w1[row*256 + col]
        L.append("            8'd%d: data = 8'sh%02X;" % (col, v & 0xFF))
    L += ["            default: data = 8'sh00;", "        endcase", "    end", "endmodule"]
    return "\n".join(L)

def gen_w2_row(row):
    L = [
        "module weight_rom_l2_r%d (" % row,
        "    input  [5:0]          addr,",
        "    output reg signed [7:0] data",
        ");",
        "    always @(*) begin",
        "        case (addr)",
    ]
    for col in range(64):
        v = w2[row*64 + col]
        L.append("            6'd%d: data = 8'sh%02X;" % (col, v & 0xFF))
    L += ["            default: data = 8'sh00;", "        endcase", "    end", "endmodule"]
    return "\n".join(L)

# --- tpu_mac_cell ---------------------------------------------------------------

TPU_MAC_CELL = (
    "module tpu_mac_cell (\n"
    "    input  wire        clk,\n"
    "    input  wire        rst_n,\n"
    "    input  wire        flush,\n"
    "    input  wire        valid_in,\n"
    "    input  wire [7:0]  pixel_in,\n"
    "    input  wire signed [7:0] weight,\n"
    "    output reg         valid_out,\n"
    "    output reg  [7:0]  pixel_out,\n"
    "    output reg  [7:0]  step_cnt,\n"
    "    output reg signed [31:0] accum\n"
    ");\n"
    "    always @(posedge clk or negedge rst_n) begin\n"
    "        if (!rst_n) begin\n"
    "            valid_out <= 1'b0; pixel_out <= 8'd0;\n"
    "            step_cnt  <= 8'd0; accum     <= 32'sd0;\n"
    "        end else if (flush) begin\n"
    "            valid_out <= 1'b0; pixel_out <= 8'd0;\n"
    "            step_cnt  <= 8'd0; accum     <= 32'sd0;\n"
    "        end else begin\n"
    "            valid_out <= valid_in;\n"
    "            pixel_out <= pixel_in;\n"
    "            if (valid_in) begin\n"
    "                accum    <= accum + $signed(weight) * $signed({1'b0, pixel_in});\n"
    "                step_cnt <= step_cnt + 8'd1;\n"
    "            end\n"
    "        end\n"
    "    end\n"
    "endmodule"
)

# --- tpu_array -----------------------------------------------------------------

def gen_tpu_array(name, n_cells, rom_prefix, addr_bits):
    L = [
        "module %s (" % name,
        "    input  wire        clk,",
        "    input  wire        rst_n,",
        "    input  wire        flush,",
        "    input  wire [7:0]  pixel_in,",
        "    input  wire        valid_in,",
        "    output wire [%d:0] accum_flat," % (n_cells*32 - 1),
        "    output wire        last_valid",
        ");",
        "",
    ]
    for k in range(n_cells):
        L.append("    wire [7:0]  px%d;" % k)
    for k in range(n_cells):
        L.append("    wire        vld%d;" % k)
    for k in range(n_cells):
        L.append("    wire [7:0]  sc%d;" % k)
    for k in range(n_cells):
        L.append("    wire signed [31:0] ac%d;" % k)
    for k in range(n_cells):
        L.append("    wire signed [7:0]  wt%d;" % k)
    L.append("")
    for k in range(n_cells):
        L.append("    %s_r%d u_wr%d (.addr(sc%d[%d:0]), .data(wt%d));"
                 % (rom_prefix, k, k, k, addr_bits-1, k))
    L.append("")
    L += [
        "    tpu_mac_cell u_c0 (",
        "        .clk(clk), .rst_n(rst_n), .flush(flush),",
        "        .valid_in(valid_in), .pixel_in(pixel_in),",
        "        .weight(wt0), .valid_out(vld0), .pixel_out(px0),",
        "        .step_cnt(sc0), .accum(ac0)",
        "    );",
    ]
    for k in range(1, n_cells):
        L += [
            "    tpu_mac_cell u_c%d (" % k,
            "        .clk(clk), .rst_n(rst_n), .flush(flush),",
            "        .valid_in(vld%d), .pixel_in(px%d)," % (k-1, k-1),
            "        .weight(wt%d), .valid_out(vld%d), .pixel_out(px%d)," % (k, k, k),
            "        .step_cnt(sc%d), .accum(ac%d)" % (k, k),
            "    );",
        ]
    L.append("")
    pack = "{" + ", ".join(["ac%d" % k for k in range(n_cells-1, -1, -1)]) + "}"
    L.append("    assign accum_flat = %s;" % pack)
    L.append("    assign last_valid = vld%d;" % (n_cells-1))
    L.append("")
    L.append("endmodule")
    return "\n".join(L)

# --- tpu_fc_engine -------------------------------------------------------------

TPU_FC_ENGINE = (
    "module tpu_fc_engine (\n"
    "    input  wire          clk,\n"
    "    input  wire          rst_n,\n"
    "    input  wire          start,\n"
    "    input  wire          layer_sel,\n"
    "    input  wire [2047:0] act_in_flat,\n"
    "    output reg  [2047:0] out_flat,\n"
    "    output reg           layer_done\n"
    ");\n"
    "    reg        arr_flush;\n"
    "    reg        arr_valid;\n"
    "    reg  [7:0] arr_pixel;\n"
    "    wire [2047:0] l1_accum;\n"
    "    wire  [319:0] l2_accum;\n"
    "    wire          l1_last_valid, l2_last_valid;\n"
    "    tpu_array_l1 u_a1 (\n"
    "        .clk(clk), .rst_n(rst_n),\n"
    "        .flush(arr_flush & ~layer_sel),\n"
    "        .pixel_in(arr_pixel),\n"
    "        .valid_in(arr_valid & ~layer_sel),\n"
    "        .accum_flat(l1_accum),\n"
    "        .last_valid(l1_last_valid)\n"
    "    );\n"
    "    tpu_array_l2 u_a2 (\n"
    "        .clk(clk), .rst_n(rst_n),\n"
    "        .flush(arr_flush & layer_sel),\n"
    "        .pixel_in(arr_pixel),\n"
    "        .valid_in(arr_valid & layer_sel),\n"
    "        .accum_flat(l2_accum),\n"
    "        .last_valid(l2_last_valid)\n"
    "    );\n"
    "    reg  [5:0]   b_addr;\n"
    "    wire signed [31:0] b1_data, b2_data;\n"
    "    bias_rom_l1 u_b1 (.addr(b_addr), .data(b1_data));\n"
    "    bias_rom_l2 u_b2 (.addr(b_addr[3:0]), .data(b2_data));\n"
    "    localparam S_IDLE  = 3'd0;\n"
    "    localparam S_FLUSH = 3'd1;\n"
    "    localparam S_FEED  = 3'd2;\n"
    "    localparam S_DRAIN = 3'd3;\n"
    "    localparam S_BIAS  = 3'd4;\n"
    "    localparam S_DONE  = 3'd5;\n"
    "    reg [2:0] state;\n"
    "    reg [7:0] feed_cnt;\n"
    "    reg [5:0] drain_cnt;\n"
    "    reg [5:0] wb_idx;\n"
    "    wire [7:0] n_in_last    = layer_sel ? 8'd63  : 8'd255;\n"
    "    wire [5:0] n_drain_last = layer_sel ? 6'd8   : 6'd62;\n"
    "    wire [5:0] n_out_last   = layer_sel ? 6'd9   : 6'd63;\n"
    "    always @(*) b_addr = wb_idx;\n"
    "    always @(posedge clk or negedge rst_n) begin\n"
    "        if (!rst_n) begin\n"
    "            state <= S_IDLE; arr_flush <= 1'b0; arr_valid <= 1'b0; arr_pixel <= 8'd0;\n"
    "            feed_cnt <= 8'd0; drain_cnt <= 6'd0; wb_idx <= 6'd0;\n"
    "            out_flat <= 2048'd0; layer_done <= 1'b0;\n"
    "        end else begin\n"
    "            arr_flush <= 1'b0; arr_valid <= 1'b0; layer_done <= 1'b0;\n"
    "            case (state)\n"
    "                S_IDLE: begin\n"
    "                    if (start) begin\n"
    "                        feed_cnt <= 8'd0; drain_cnt <= 6'd0; wb_idx <= 6'd0;\n"
    "                        state <= S_FLUSH;\n"
    "                    end\n"
    "                end\n"
    "                S_FLUSH: begin\n"
    "                    arr_flush <= 1'b1; feed_cnt <= 8'd0; state <= S_FEED;\n"
    "                end\n"
    "                S_FEED: begin\n"
    "                    arr_valid <= 1'b1;\n"
    "                    arr_pixel <= act_in_flat[feed_cnt * 8 +: 8];\n"
    "                    if (feed_cnt == n_in_last) begin\n"
    "                        drain_cnt <= 6'd0; state <= S_DRAIN;\n"
    "                    end else begin\n"
    "                        feed_cnt <= feed_cnt + 8'd1;\n"
    "                    end\n"
    "                end\n"
    "                S_DRAIN: begin\n"
    "                    if (drain_cnt == n_drain_last) begin\n"
    "                        wb_idx <= 6'd0; state <= S_BIAS;\n"
    "                    end else begin\n"
    "                        drain_cnt <= drain_cnt + 6'd1;\n"
    "                    end\n"
    "                end\n"
    "                S_BIAS: begin\n"
    "                    if (layer_sel == 1'b0)\n"
    "                        out_flat[wb_idx * 32 +: 32] <=\n"
    "                            $signed(l1_accum[wb_idx * 32 +: 32]) + b1_data;\n"
    "                    else\n"
    "                        out_flat[wb_idx * 32 +: 32] <=\n"
    "                            $signed(l2_accum[wb_idx * 32 +: 32]) + b2_data;\n"
    "                    if (wb_idx == n_out_last) begin\n"
    "                        state <= S_DONE;\n"
    "                    end else begin\n"
    "                        wb_idx <= wb_idx + 6'd1;\n"
    "                    end\n"
    "                end\n"
    "                S_DONE: begin\n"
    "                    layer_done <= 1'b1; state <= S_IDLE;\n"
    "                end\n"
    "                default: state <= S_IDLE;\n"
    "            endcase\n"
    "        end\n"
    "    end\n"
    "endmodule"
)

# --- uart_rx: byte_count [7:0] for 256-byte frames ----------------------------

UART_RX = (
    "module uart_rx (\n"
    "    input  wire       clk,\n"
    "    input  wire       rst_n,\n"
    "    input  wire       rxd,\n"
    "    output reg  [7:0] rx_byte,\n"
    "    output reg        rx_valid,\n"
    "    output reg        frame_done,\n"
    "    output reg  [7:0] byte_count\n"
    ");\n"
    "    parameter CLKS_PER_BIT = 434;\n"
    "    reg rxd_s0, rxd_s1;\n"
    "    always @(posedge clk or negedge rst_n) begin\n"
    "        if (!rst_n) begin rxd_s0 <= 1'b1; rxd_s1 <= 1'b1; end\n"
    "        else        begin rxd_s0 <= rxd;   rxd_s1 <= rxd_s0; end\n"
    "    end\n"
    "    localparam S_IDLE  = 2'd0;\n"
    "    localparam S_START = 2'd1;\n"
    "    localparam S_DATA  = 2'd2;\n"
    "    localparam S_STOP  = 2'd3;\n"
    "    reg [1:0] state;\n"
    "    reg [9:0] clk_cnt;\n"
    "    reg [2:0] bit_idx;\n"
    "    reg [7:0] shift_reg;\n"
    "    always @(posedge clk or negedge rst_n) begin\n"
    "        if (!rst_n) begin\n"
    "            state <= S_IDLE; clk_cnt <= 10'd0; bit_idx <= 3'd0;\n"
    "            shift_reg <= 8'd0; rx_byte <= 8'd0; rx_valid <= 1'b0;\n"
    "            frame_done <= 1'b0; byte_count <= 8'd0;\n"
    "        end else begin\n"
    "            rx_valid <= 1'b0; frame_done <= 1'b0;\n"
    "            case (state)\n"
    "                S_IDLE: begin\n"
    "                    clk_cnt <= 10'd0; bit_idx <= 3'd0;\n"
    "                    if (rxd_s1 == 1'b0) state <= S_START;\n"
    "                end\n"
    "                S_START: begin\n"
    "                    if (clk_cnt == (CLKS_PER_BIT / 2 - 1)) begin\n"
    "                        clk_cnt <= 10'd0;\n"
    "                        state   <= (rxd_s1 == 1'b0) ? S_DATA : S_IDLE;\n"
    "                    end else clk_cnt <= clk_cnt + 10'd1;\n"
    "                end\n"
    "                S_DATA: begin\n"
    "                    if (clk_cnt == (CLKS_PER_BIT - 1)) begin\n"
    "                        clk_cnt <= 10'd0;\n"
    "                        shift_reg[bit_idx] <= rxd_s1;\n"
    "                        if (bit_idx == 3'd7) begin bit_idx <= 3'd0; state <= S_STOP; end\n"
    "                        else                 bit_idx <= bit_idx + 3'd1;\n"
    "                    end else clk_cnt <= clk_cnt + 10'd1;\n"
    "                end\n"
    "                S_STOP: begin\n"
    "                    if (clk_cnt == (CLKS_PER_BIT - 1)) begin\n"
    "                        clk_cnt <= 10'd0; state <= S_IDLE;\n"
    "                        rx_byte <= shift_reg; rx_valid <= 1'b1;\n"
    "                        if (byte_count == 8'd255) begin byte_count <= 8'd0; frame_done <= 1'b1; end\n"
    "                        else                           byte_count <= byte_count + 8'd1;\n"
    "                    end else clk_cnt <= clk_cnt + 10'd1;\n"
    "                end\n"
    "                default: state <= S_IDLE;\n"
    "            endcase\n"
    "        end\n"
    "    end\n"
    "endmodule"
)

# --- relu64 -------------------------------------------------------------------

def make_relu64(shift):
    return (
        "module relu64 #(parameter ACTV_SHIFT = %d) (\n" % shift +
        "    input  wire [2047:0] in_flat,\n"
        "    output wire  [511:0] out_flat\n"
        ");\n"
        "    genvar i;\n"
        "    generate\n"
        "        for (i = 0; i < 64; i = i + 1) begin : gen_relu\n"
        "            wire signed [31:0] val     = $signed(in_flat[i*32 +: 32]);\n"
        "            wire signed [31:0] shifted = val >>> ACTV_SHIFT;\n"
        "            assign out_flat[i*8 +: 8] =\n"
        "                (shifted <= 32'sd0)   ? 8'sh00 :\n"
        "                (shifted >  32'sd127) ? 8'sh7F :\n"
        "                                        shifted[7:0];\n"
        "        end\n"
        "    endgenerate\n"
        "endmodule"
    )

RELU64 = make_relu64(ACTV_SHIFT)

# --- nn_controller ------------------------------------------------------------

NN_CONTROLLER = (
    "module nn_controller (\n"
    "    input  wire          clk,\n"
    "    input  wire          rst_n,\n"
    "    input  wire  [7:0]   rx_byte,\n"
    "    input  wire          rx_valid,\n"
    "    output reg  [2047:0] fc_act_in_flat,\n"
    "    output reg           fc_start,\n"
    "    output reg           fc_layer_sel,\n"
    "    input  wire          fc_layer_done,\n"
    "    input  wire [2047:0] fc_out_flat,\n"
    "    input  wire  [511:0] relu_out_flat,\n"
    "    input  wire    [3:0] argmax_digit,\n"
    "    output reg     [3:0] digit_reg,\n"
    "    output reg     [1:0] led_status\n"
    ");\n"
    "    reg [2047:0] img_buf;\n"
    "    reg    [7:0] load_cnt;\n"
    "    localparam S_IDLE     = 3'd0;\n"
    "    localparam S_RECV     = 3'd1;\n"
    "    localparam S_START_L1 = 3'd2;\n"
    "    localparam S_INFER_L1 = 3'd3;\n"
    "    localparam S_RELU     = 3'd4;\n"
    "    localparam S_INFER_L2 = 3'd5;\n"
    "    localparam S_ARGMAX   = 3'd6;\n"
    "    localparam S_SHOW     = 3'd7;\n"
    "    reg [2:0] state;\n"
    "    always @(posedge clk or negedge rst_n) begin\n"
    "        if (!rst_n) begin\n"
    "            state <= S_IDLE; img_buf <= 2048'd0; load_cnt <= 8'd0;\n"
    "            fc_act_in_flat <= 2048'd0; fc_start <= 1'b0; fc_layer_sel <= 1'b0;\n"
    "            digit_reg <= 4'd0; led_status <= 2'b00;\n"
    "        end else begin\n"
    "            fc_start <= 1'b0;\n"
    "            case (state)\n"
    "                S_IDLE: begin\n"
    "                    led_status <= 2'b00; load_cnt <= 8'd0;\n"
    "                    if (rx_valid) begin\n"
    "                        img_buf[0 +: 8] <= rx_byte; load_cnt <= 8'd1; state <= S_RECV;\n"
    "                    end\n"
    "                end\n"
    "                S_RECV: begin\n"
    "                    led_status <= 2'b00;\n"
    "                    if (rx_valid) begin\n"
    "                        img_buf[load_cnt * 8 +: 8] <= rx_byte;\n"
    "                        if (load_cnt == 8'd255) begin load_cnt <= 8'd0; state <= S_START_L1; end\n"
    "                        else                         load_cnt <= load_cnt + 8'd1;\n"
    "                    end\n"
    "                end\n"
    "                S_START_L1: begin\n"
    "                    led_status <= 2'b01;\n"
    "                    fc_act_in_flat <= img_buf;\n"
    "                    fc_layer_sel   <= 1'b0;\n"
    "                    fc_start       <= 1'b1;\n"
    "                    state          <= S_INFER_L1;\n"
    "                end\n"
    "                S_INFER_L1: begin\n"
    "                    led_status <= 2'b01;\n"
    "                    if (fc_layer_done) state <= S_RELU;\n"
    "                end\n"
    "                S_RELU: begin\n"
    "                    led_status     <= 2'b10;\n"
    "                    fc_act_in_flat <= {1536'd0, relu_out_flat};\n"
    "                    fc_layer_sel   <= 1'b1;\n"
    "                    fc_start       <= 1'b1;\n"
    "                    state          <= S_INFER_L2;\n"
    "                end\n"
    "                S_INFER_L2: begin\n"
    "                    led_status <= 2'b10;\n"
    "                    if (fc_layer_done) state <= S_ARGMAX;\n"
    "                end\n"
    "                S_ARGMAX: begin\n"
    "                    led_status <= 2'b11;\n"
    "                    digit_reg  <= argmax_digit;\n"
    "                    state      <= S_SHOW;\n"
    "                end\n"
    "                S_SHOW: begin\n"
    "                    led_status <= 2'b11;\n"
    "                    if (rx_valid) begin\n"
    "                        img_buf[0 +: 8] <= rx_byte; load_cnt <= 8'd1; state <= S_RECV;\n"
    "                    end\n"
    "                end\n"
    "                default: state <= S_IDLE;\n"
    "            endcase\n"
    "        end\n"
    "    end\n"
    "endmodule"
)

# --- nn_top -------------------------------------------------------------------

NN_TOP = (
    "module nn_top (\n"
    "    input  wire        CLOCK_50,\n"
    "    input  wire [3:0]  KEY,\n"
    "    input  wire        UART_RXD,\n"
    "    output wire [17:0] LEDR,\n"
    "    output wire [6:0]  HEX0,\n"
    "    output wire [6:0]  HEX1,\n"
    "    output wire [6:0]  HEX2,\n"
    "    output wire [6:0]  HEX3,\n"
    "    output wire [6:0]  HEX4,\n"
    "    output wire [6:0]  HEX5,\n"
    "    output wire [6:0]  HEX6,\n"
    "    output wire [6:0]  HEX7\n"
    ");\n"
    "    wire rst_n = KEY[3];\n"
    "    wire [7:0]  rx_byte;\n"
    "    wire        rx_valid;\n"
    "    wire        frame_done;\n"
    "    wire [7:0]  byte_count;\n"
    "    uart_rx u_uart (\n"
    "        .clk(CLOCK_50), .rst_n(rst_n), .rxd(UART_RXD),\n"
    "        .rx_byte(rx_byte), .rx_valid(rx_valid),\n"
    "        .frame_done(frame_done), .byte_count(byte_count)\n"
    "    );\n"
    "    wire [2047:0] fc_act_in_flat;\n"
    "    wire          fc_start;\n"
    "    wire          fc_layer_sel;\n"
    "    wire          fc_layer_done;\n"
    "    wire [2047:0] fc_out_flat;\n"
    "    tpu_fc_engine u_fc (\n"
    "        .clk(CLOCK_50), .rst_n(rst_n), .start(fc_start),\n"
    "        .layer_sel(fc_layer_sel), .act_in_flat(fc_act_in_flat),\n"
    "        .out_flat(fc_out_flat), .layer_done(fc_layer_done)\n"
    "    );\n"
    "    wire [511:0] relu_out_flat;\n"
    "    relu64 u_relu (.in_flat(fc_out_flat), .out_flat(relu_out_flat));\n"
    "    wire [3:0] argmax_digit;\n"
    "    argmax10 u_argmax (.in_flat(fc_out_flat[511:0]), .digit(argmax_digit));\n"
    "    wire [3:0] digit_out;\n"
    "    wire [1:0] led_status;\n"
    "    nn_controller u_ctrl (\n"
    "        .clk(CLOCK_50), .rst_n(rst_n),\n"
    "        .rx_byte(rx_byte), .rx_valid(rx_valid),\n"
    "        .fc_act_in_flat(fc_act_in_flat), .fc_start(fc_start),\n"
    "        .fc_layer_sel(fc_layer_sel), .fc_layer_done(fc_layer_done),\n"
    "        .fc_out_flat(fc_out_flat), .relu_out_flat(relu_out_flat),\n"
    "        .argmax_digit(argmax_digit), .digit_reg(digit_out), .led_status(led_status)\n"
    "    );\n"
    "    localparam SEG_BLANK = 7'b1111111;\n"
    "    localparam SEG_d     = 7'b0100001;\n"
    "    wire [6:0] digit_seg;\n"
    "    hex_decoder u_hex0 (.digit(digit_out), .seg(digit_seg));\n"
    "    reg [6:0] hex0_reg, hex1_reg;\n"
    "    always @(posedge CLOCK_50 or negedge rst_n) begin\n"
    "        if (!rst_n) begin hex0_reg <= SEG_BLANK; hex1_reg <= SEG_BLANK; end\n"
    "        else begin\n"
    "            hex0_reg <= digit_seg;\n"
    "            hex1_reg <= (led_status == 2'b11) ? SEG_d : SEG_BLANK;\n"
    "        end\n"
    "    end\n"
    "    assign HEX0 = hex0_reg;\n"
    "    assign HEX1 = hex1_reg;\n"
    "    assign HEX2 = SEG_BLANK; assign HEX3 = SEG_BLANK;\n"
    "    assign HEX4 = SEG_BLANK; assign HEX5 = SEG_BLANK;\n"
    "    assign HEX6 = SEG_BLANK; assign HEX7 = SEG_BLANK;\n"
    "    assign LEDR[17:16] = led_status;\n"
    "    assign LEDR[15:8]  = 8'b0;\n"
    "    assign LEDR[7:0]   = byte_count;\n"
    "endmodule"
)

# --- Assemble tpu_all_rtl.v ---------------------------------------------------

sections = []
sections.append(("1. hex_decoder", extract_module(misc_src, "hex_decoder")))
for row in range(64):
    sections.append(("2.%d. weight_rom_l1_r%d  -- W1 row %d, 256 x INT8" % (row, row, row),
                     gen_w1_row(row)))
for row in range(10):
    sections.append(("3.%d. weight_rom_l2_r%d  -- W2 row %d, 64 x INT8" % (row, row, row),
                     gen_w2_row(row)))
sections.append(("4. bias_rom_l1",  extract_module(bias_l1_src, "bias_rom_l1")))
sections.append(("5. bias_rom_l2",  extract_module(bias_l2_src, "bias_rom_l2")))
sections.append(("6. uart_rx  -- byte_count [7:0] for 256-byte frames", UART_RX))
sections.append(("7. relu64  -- 64 neurons, in=2048b out=512b", RELU64))
sections.append(("8. argmax10", extract_module(misc_src, "argmax10")))
sections.append(("9. tpu_mac_cell  -- step_cnt [7:0] for up to 256 inputs", TPU_MAC_CELL))
sections.append(("10. tpu_array_l1  -- 64 cells chained, data flows right as wave",
                 gen_tpu_array("tpu_array_l1", 64, "weight_rom_l1", 8)))
sections.append(("11. tpu_array_l2  -- 10 cells chained",
                 gen_tpu_array("tpu_array_l2", 10, "weight_rom_l2", 6)))
sections.append(("12. tpu_fc_engine  -- FSM FLUSH->FEED->DRAIN->BIAS, 16x16 systolic", TPU_FC_ENGINE))
sections.append(("13. nn_controller  -- 256-byte input buffer, 2048-bit buses", NN_CONTROLLER))
sections.append(("14. nn_top  -- 16x16 TPU top level", NN_TOP))

HDR = (
    "// " + "="*77 + "\n"
    "// tpu_all_rtl.v -- NN Digit Classifier, 16x16 TRUE systolic array TPU\n"
    "//\n"
    "// Architecture: 1-D weight-stationary systolic chain\n"
    "//   FSM per layer: FLUSH(1) -> FEED(N_IN) -> DRAIN(N_OUT-1) -> BIAS(N_OUT) -> DONE\n"
    "//   L1 (256->64): 1+256+63+64 = 384 cycles\n"
    "//   L2 ( 64->10): 1+ 64+ 9+10 =  84 cycles\n"
    "//\n"
    "// Weight ROMs: weight_rom_l1_r0..r63 addr[7:0] 256 entries\n"
    "//              weight_rom_l2_r0..r9  addr[5:0]  64 entries\n"
    "// " + "="*77 + "\n\n"
)

out = HDR
for title, code in sections:
    sep = "=" * 77
    out += "// %s\n// %s\n// %s\n" % (sep, title, sep)
    out += code.strip() + "\n\n"

with open(DST, "w", encoding="utf-8") as f:
    f.write(out)

lines = out.count("\n")
print("Written %s  (%d lines)" % (DST, lines))

content = open(DST, encoding="utf-8").read()
assert "tpu_fc_engine u_fc"  in content, "nn_top patch failed"
assert "tpu_mac_cell"        in content, "tpu_mac_cell missing"
assert "weight_rom_l1_r63"   in content, "L1 row 63 missing"
assert "weight_rom_l2_r9"    in content, "L2 row 9 missing"
assert "2048'd0"             in content, "2048-bit reset missing"
assert "[2047:0]"            in content, "2048-bit bus missing"
assert "8'd255"              in content, "256-byte count missing"
assert "relu64"              in content, "relu64 missing"
assert "1536'd0"             in content, "relu pad missing"

import re as _re
mod_r3 = _re.search(r"module weight_rom_l1_r3\b.*?endmodule", content, _re.DOTALL).group(0)
m = _re.search(r"8'd5:\s*data\s*=\s*8'sh([0-9A-Fa-f]+)", mod_r3)
assert m, "addr 5 not found in r3"
rom_val = int(m.group(1), 16)
if rom_val >= 0x80: rom_val -= 0x100
expected = w1[3*256 + 5]
assert rom_val == expected, "weight mismatch: got %d expected %d" % (rom_val, expected)
print("Weight spot-check W1[3,5]: OK (%d)" % expected)
print("All checks passed. DONE.")
