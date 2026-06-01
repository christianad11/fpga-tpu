`timescale 1ns/1ps

module tb_tpu_smoke;
    localparam CLK_PERIOD   = 20;   // 50 MHz
    localparam CLKS_PER_BIT = 434;  // 115200 baud at 50 MHz

    reg        clk;
    reg        rst_n;
    reg        uart_rxd;
    wire [17:0] ledr;
    wire [6:0]  hex0, hex1, hex2, hex3, hex4, hex5, hex6, hex7;

    nn_top dut (
        .CLOCK_50(clk),
        .KEY({rst_n, 3'b111}),
        .UART_RXD(uart_rxd),
        .LEDR(ledr),
        .HEX0(hex0),
        .HEX1(hex1),
        .HEX2(hex2),
        .HEX3(hex3),
        .HEX4(hex4),
        .HEX5(hex5),
        .HEX6(hex6),
        .HEX7(hex7)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task uart_send_byte;
        input [7:0] data;
        integer bit_idx;
        begin
            uart_rxd = 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);

            for (bit_idx = 0; bit_idx < 8; bit_idx = bit_idx + 1) begin
                uart_rxd = data[bit_idx];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end

            uart_rxd = 1'b1;
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    task send_blank_image;
        integer byte_idx;
        begin
            for (byte_idx = 0; byte_idx < 256; byte_idx = byte_idx + 1) begin
                uart_send_byte(8'd0);
            end
        end
    endtask

    task wait_for_done;
        integer cycles;
        begin
            cycles = 0;
            while (!ledr[17] && cycles < 20000) begin
                cycles = cycles + 1;
                @(posedge clk);
            end

            if (!ledr[17]) begin
                $display("FAIL: inference did not finish");
                $finish;
            end
        end
    endtask

    initial begin
        $dumpfile("tb_tpu_smoke.vcd");
        $dumpvars(0, tb_tpu_smoke);

        rst_n = 1'b0;
        uart_rxd = 1'b1;
        repeat (10) @(posedge clk);

        rst_n = 1'b1;
        repeat (10) @(posedge clk);

        send_blank_image;
        wait_for_done;

        $display("PASS: TPU accepted one 16x16 UART frame and completed inference");
        $display("Predicted digit on LEDR[3:0] = %0d", ledr[3:0]);
        repeat (20) @(posedge clk);
        $finish;
    end
endmodule
