// nikhilam_mac_int4.sv
// Adaptive Radix-2^k Base-Deviation Nikhilam 4-bit MAC Unit
// Author: Karthik Srinivasan
//
// Computes: acc_out = acc_in + (w_in * x_in)
// Formula:  X * Y = ((X - dy) << 3) + (dx * dy)
// where dx = 8 - X, dy = 8 - Y, Base B_0 = 8 (k = 3).
//
// Architectural Operand Isolation (Input Clamping to Zero):
// - zero_bypass:  Multiplier inputs clamped to 0 via operand isolation when dx==0 || dy==0
// - unit_bypass:  Multiplier inputs clamped to 0 via operand isolation when |dx|==1 || |dy|==1
// - active_mult:  Residual multiplier inputs unmasked ONLY for rare outliers (~3-4% duty in decode)
//
// Accumulator Semantics & Scope:
// - Single-lane evaluated unit-cell prototype with signed 16-bit accumulator [-32768..32767].
// - Evaluates standard two's-complement wraparound semantics on accumulation overflow.
// - Full-scale hardware accelerator tiles employ hierarchical block reduction tiling
//   where each 16-bit tile sub-accumulation starts at zero (acc_in = 0):
//   * Centered mode ((W-8)*(X-8)): K_tile <= 256 terms (max 256 * 64 = 16,384 <= 32,767).
//   * Raw unsigned mode (W*X): K_tile <= 145 terms (max 145 * 225 = 32,625 <= 32,767;
//     note that 256 raw terms can reach 57,600, wrapping to -7,936).
//   * Alternatively, accelerator tiles deploy 32-bit accumulator registers (standard in commercial Tensor Cores).

`timescale 1ns/1ps

module nikhilam_mac_int4 #(
    parameter bit CENTERED_MODE = 1'b0  // 0: full dot-product W*X; 1: centered dot-product (W-8)*(X-8)
)(
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,              // 4-bit quantized weight [0..15]
    input  logic [3:0]  x_in,              // 4-bit quantized activation [0..15]
    input  logic signed [15:0] acc_in,     // 16-bit accumulation running sum (wraparound semantics)
    output logic signed [15:0] acc_out,    // 16-bit accumulated output (wraparound semantics)
    output logic        valid_out,
    output logic        zero_bypass_flag,  // High when multiplier core is frozen
    output logic        unit_bypass_flag,  // High when multiplier is bypassed via shift-add
    output logic        active_mult_flag   // High when outlier multiplier toggles
);

    localparam signed [4:0] BASE = 5'sd8; // B_0 = 2^3

    // Pipeline Stage 1: Input & Deviation Registers
    logic [3:0]  w_r, x_r;
    logic signed [15:0] acc_r;
    logic        vld_r;

    // Signed deviations from Base 8: range [-7 .. +8]
    logic signed [4:0] dw; // BASE - w_r
    logic signed [4:0] dx; // BASE - x_r

    assign dw = BASE - $signed({1'b0, w_r});
    assign dx = BASE - $signed({1'b0, x_r});

    // Path classification
    logic is_zero_bypass;
    logic is_unit_bypass;
    logic is_active_mult;

    assign is_zero_bypass = (dw == 5'sd0) || (dx == 5'sd0);
    assign is_unit_bypass = !is_zero_bypass && ((dw == 5'sd1) || (dw == -5'sd1) || (dx == 5'sd1) || (dx == -5'sd1));
    assign is_active_mult = !is_zero_bypass && !is_unit_bypass;

    // Base cross-term: (X - dy) = w_r - dx
    // Shift by 3 is purely wire-routing: term << 3
    // In CENTERED_MODE, shift_term is tied to 0 as the centered product is dw * dx
    logic signed [5:0] cross_term;
    logic signed [8:0] shift_term; // cross_term << 3
    assign cross_term = $signed({1'b0, w_r}) - dx;
    assign shift_term = CENTERED_MODE ? 9'sd0 : {cross_term, 3'b000};

    // Operand-isolated residual multiplier logic (inputs clamped to zero on bypass to eliminate dynamic switching)
    // The multiplier array only evaluates dx * dy when is_active_mult is asserted
    logic signed [4:0] res_a, res_b;
    logic signed [9:0] res_mult_out;
    assign res_a = is_active_mult ? dw : 5'sd0;
    assign res_b = is_active_mult ? dx : 5'sd0;
    assign res_mult_out = res_a * res_b;

    // Unit-bypass residual selection (avoids multiplication)
    // When |d| == 1, cross product is (+/- 1) * d = +/- d
    logic signed [4:0] unit_residual;
    always_comb begin
        if (dw == 5'sd1)       unit_residual = dx;
        else if (dw == -5'sd1) unit_residual = -dx;
        else if (dx == 5'sd1)  unit_residual = dw;
        else if (dx == -5'sd1) unit_residual = -dw;
        else                   unit_residual = 5'sd0;
    end

    // Final product assembly
    logic signed [9:0] final_product;
    always_comb begin
        if (is_zero_bypass) begin
            final_product = $signed(shift_term);
        end else if (is_unit_bypass) begin
            final_product = $signed(shift_term) + $signed({{5{unit_residual[4]}}, unit_residual});
        end else begin
            final_product = $signed(shift_term) + res_mult_out;
        end
    end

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
                acc_out          <= acc_r + $signed({{6{final_product[9]}}, final_product});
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
