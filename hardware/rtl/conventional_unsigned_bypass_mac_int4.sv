// conventional_unsigned_bypass_mac_int4.sv
// Conventional Unsigned 4-bit MAC with Direct {7, 8, 9} Bypass Logic
// Author: Karthik Srinivasan
//
// Direct Unsigned Baseline Comparator for Adaptive Radix-2^k Nikhilam MAC:
// Directly detects codes 7, 8, and 9 without offset-binary centering:
//   - Code 8: Product = Operand << 3 (hardwired wire shift)
//   - Code 7: Product = (Operand << 3) - Operand (wire shift minus operand)
//   - Code 9: Product = (Operand << 3) + Operand (wire shift plus operand)
//   - Outliers: Product = W * X via 4x4 unsigned multiplier
//
// Target Process: ASAP7 7nm FinFET standard cell library @ 1 GHz clock.

`timescale 1ns/1ps

module conventional_unsigned_bypass_mac_int4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,              // 4-bit unsigned weight [0..15]
    input  logic [3:0]  x_in,              // 4-bit unsigned activation [0..15]
    input  logic signed [15:0] acc_in,     // 16-bit accumulation running sum
    output logic signed [15:0] acc_out,    // 16-bit accumulated output
    output logic        valid_out,
    output logic        zero_bypass_flag,  // High when operand is 8 (or 0)
    output logic        unit_bypass_flag,  // High when operand is 7 or 9
    output logic        active_mult_flag   // High when full 4x4 unsigned multiplier toggles
);

    // Pipeline Stage 1: Input registers
    logic [3:0]  w_r, x_r;
    logic signed [15:0] acc_r;
    logic        vld_r;

    // Direct code detection for 7, 8, 9
    logic w_is_8, x_is_8;
    logic w_is_7, x_is_7;
    logic w_is_9, x_is_9;
    logic w_is_0, x_is_0;

    assign w_is_8 = (w_r == 4'd8);
    assign x_is_8 = (x_r == 4'd8);
    assign w_is_7 = (w_r == 4'd7);
    assign x_is_7 = (x_r == 4'd7);
    assign w_is_9 = (w_r == 4'd9);
    assign x_is_9 = (x_r == 4'd9);
    assign w_is_0 = (w_r == 4'd0);
    assign x_is_0 = (x_r == 4'd0);

    logic is_zero_bypass;
    logic is_unit_bypass;
    logic is_active_mult;

    assign is_zero_bypass = w_is_0 || x_is_0 || w_is_8 || x_is_8;
    assign is_unit_bypass = !is_zero_bypass && (w_is_7 || x_is_7 || w_is_9 || x_is_9);
    assign is_active_mult = !is_zero_bypass && !is_unit_bypass;

    // Shift-and-Add/Sub Unit for 7, 8, 9
    logic [7:0] shift_product;
    always_comb begin
        if (w_is_0 || x_is_0) begin
            shift_product = 8'd0;
        end else if (w_is_8) begin
            shift_product = {1'b0, x_r, 3'b000};
        end else if (x_is_8) begin
            shift_product = {1'b0, w_r, 3'b000};
        end else if (w_is_7) begin
            shift_product = {1'b0, x_r, 3'b000} - {4'd0, x_r};
        end else if (x_is_7) begin
            shift_product = {1'b0, w_r, 3'b000} - {4'd0, w_r};
        end else if (w_is_9) begin
            shift_product = {1'b0, x_r, 3'b000} + {4'd0, x_r};
        end else if (x_is_9) begin
            shift_product = {1'b0, w_r, 3'b000} + {4'd0, w_r};
        end else begin
            shift_product = 8'd0;
        end
    end

    // Full 4x4 unsigned multiplier core (enabled ONLY when is_active_mult is true)
    logic [3:0] mult_a, mult_b;
    logic [7:0] mult_out;
    assign mult_a = is_active_mult ? w_r : 4'd0;
    assign mult_b = is_active_mult ? x_r : 4'd0;
    assign mult_out = mult_a * mult_b;

    // Product selection multiplexer
    logic [7:0] raw_product;
    assign raw_product = is_active_mult ? mult_out : shift_product;

    // Pipeline Stage 2: Accumulator Output
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_r              <= 4'd0;
            x_r              <= 4'd0;
            acc_r            <= 16'sd0;
            vld_r            <= 1'b0;
            acc_out          <= 16'sd0;
            valid_out        <= 1'b0;
            zero_bypass_flag <= 1'b0;
            unit_bypass_flag <= 1'b0;
            active_mult_flag <= 1'b0;
        end else begin
            w_r   <= w_in;
            x_r   <= x_in;
            acc_r <= acc_in;
            vld_r <= valid_in;

            if (vld_r) begin
                acc_out          <= acc_r + $signed({8'd0, raw_product});
                valid_out        <= 1'b1;
                zero_bypass_flag <= is_zero_bypass;
                unit_bypass_flag <= is_unit_bypass;
                active_mult_flag <= is_active_mult;
            end else begin
                valid_out        <= 1'b0;
                zero_bypass_flag <= 1'b0;
                unit_bypass_flag <= 1'b0;
                active_mult_flag <= 1'b0;
            end
        end
    end

endmodule
