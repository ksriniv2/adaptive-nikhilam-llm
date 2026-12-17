// conventional_mac_int4.sv
// Baseline Conventional 4-bit Multiply-Accumulate (MAC) Unit
// Author: Karthik Srinivasan
//
// Computes: acc_out = acc_in + (w_in * x_in)
// Standard architecture: Array/Booth multiplier + ripple-carry accumulator.

`timescale 1ns/1ps

module conventional_mac_int4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,      // 4-bit quantized weight [0..15]
    input  logic [3:0]  x_in,      // 4-bit quantized activation [0..15]
    input  logic signed [15:0] acc_in, // 16-bit accumulation running sum
    output logic signed [15:0] acc_out,// 16-bit accumulated output
    output logic        valid_out
);

    // Pipeline registers
    logic [3:0]  w_reg, x_reg;
    logic signed [15:0] acc_reg;
    logic        vld_reg;

    // Full 4x4 unsigned multiplication core
    logic [7:0]  mult_product;
    assign mult_product = w_reg * x_reg;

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
                acc_out   <= acc_reg + $signed({8'd0, mult_product});
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end

endmodule
