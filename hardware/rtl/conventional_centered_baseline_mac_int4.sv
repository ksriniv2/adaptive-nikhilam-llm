// conventional_centered_baseline_mac_int4.sv
// Ungated Baseline Conventional Centered 4-bit Multiply-Accumulate (MAC) Unit
// Author: Karthik Srinivasan
//
// Computes centered dot product: acc_out = acc_in + (w_c * x_c)
// where w_c = {~w_r[3], w_r[2:0]} and x_c = {~x_r[3], x_r[2:0]}
// No operand isolation or bypass muxing (continuous 4x4 signed multiplier).

`timescale 1ns/1ps

module conventional_centered_baseline_mac_int4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,              // 4-bit quantized weight [0..15]
    input  logic [3:0]  x_in,              // 4-bit quantized activation [0..15]
    input  logic signed [15:0] acc_in,     // 16-bit accumulation running sum
    output logic signed [15:0] acc_out,    // 16-bit accumulated output
    output logic        valid_out
);

    // Pipeline registers
    logic [3:0]  w_reg, x_reg;
    logic signed [15:0] acc_reg;
    logic        vld_reg;

    // Offset-binary centering: invert MSB to map [0..15] -> [-8..+7]
    logic signed [3:0] w_c, x_c;
    assign w_c = {~w_reg[3], w_reg[2:0]};
    assign x_c = {~x_reg[3], x_reg[2:0]};

    // Continuous 4x4 signed multiplier core (no bypass / no operand isolation)
    logic signed [7:0] mult_product;
    assign mult_product = w_c * x_c;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg     <= 4'd0;
            x_reg     <= 4'd0;
            acc_reg   <= 16'sd0;
            vld_reg   <= 1'b0;
            acc_out   <= 16'sd0;
            valid_out <= 1'b0;
        end else begin
            w_reg     <= w_in;
            x_reg     <= x_in;
            acc_reg   <= acc_in;
            vld_reg   <= valid_in;

            if (vld_reg) begin
                acc_out   <= acc_reg + $signed({{8{mult_product[7]}}, mult_product});
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end

endmodule
