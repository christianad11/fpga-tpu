# =============================================================================
# simulate_tpu.do -- ModelSim / Questa smoke simulation for the 16x16 TPU
#
# Usage from this folder:
#   vsim -c -do simulate_tpu.do
#
# Usage from the parent repo:
#   vsim -c -do "cd {tpu 16x16}; do simulate_tpu.do"
# =============================================================================

if {[file exists work]} { vdel -all -lib work }
vlib work
vmap work work

vlog -work work tpu_all_rtl.v tb_tpu_smoke.v

vsim -t 1ps -lib work tb_tpu_smoke

add wave -divider "SYSTEM"
add wave -hex sim:/tb_tpu_smoke/dut/CLOCK_50
add wave -hex sim:/tb_tpu_smoke/dut/UART_RXD
add wave -hex sim:/tb_tpu_smoke/ledr
add wave -hex sim:/tb_tpu_smoke/hex0
add wave -hex sim:/tb_tpu_smoke/hex1

add wave -divider "CONTROLLER"
add wave -hex sim:/tb_tpu_smoke/dut/u_ctrl/state
add wave -hex sim:/tb_tpu_smoke/dut/u_ctrl/load_cnt
add wave -hex sim:/tb_tpu_smoke/dut/u_ctrl/digit_reg
add wave -hex sim:/tb_tpu_smoke/dut/u_ctrl/led_status

add wave -divider "UART"
add wave -hex sim:/tb_tpu_smoke/dut/u_uart/rx_byte
add wave -hex sim:/tb_tpu_smoke/dut/u_uart/rx_valid
add wave -uns sim:/tb_tpu_smoke/dut/u_uart/byte_count

add wave -divider "TPU FC ENGINE"
add wave -hex sim:/tb_tpu_smoke/dut/u_fc/state
add wave -hex sim:/tb_tpu_smoke/dut/u_fc/feed_cnt
add wave -hex sim:/tb_tpu_smoke/dut/u_fc/drain_cnt
add wave -hex sim:/tb_tpu_smoke/dut/u_fc/wb_idx
add wave -hex sim:/tb_tpu_smoke/dut/u_fc/layer_done

configure wave -timelineunits ns
run -all

puts ""
puts "Simulation complete. The transcript should include a PASS line."
