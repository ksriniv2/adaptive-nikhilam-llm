// conventional_centered_mac_int4.sv
// Conventional Centered 4-bit Multiply-Accumulate (MAC) Unit with 0 and +/-1 Bypasses
// Author: Karthik Srinivasan
//
// Baseline Comparator for Adaptive Radix-2^k Nikhilam MAC:
// Centers unsigned offset-binary INT4 inputs [0..15] around centroid 8:
// Converting offset-binary [0..15] (Z=8) to 4-bit 2's complement [-8..+7] is
// achieved by inverting MSB bit 3: w_c = {~w_in[3], w_in[2:0]}.
//
// Bypass classification:
//   - zero_bypass: w_c == 0 || x_c == 0 (product = 0)
//   - unit_bypass: |w_c| == 1 || |x_c| == 1 (product = +/- x_c or +/- w_c)
//   - active_mult: |w_c| >= 2 && |x_c| >= 2 (product = w_c * x_c via 4x4 signed multiplier)
//
// Computes centered dot product: acc_out = acc_in + (w_c * x_c)
// Target Process: ASAP7 7nm FinFET standard cell library @ 1 GHz clock.
//
// Operand Isolation & Accumulator Semantics:
// - Multiplier inputs are clamped to zero when bypassed (operand isolation) to prevent internal switching.
// - 16-bit signed accumulator [-32768..32767] evaluates standard two's-complement wraparound semantics.
// - For centered dot products where each 16-bit tile starts at zero (acc_in = 0),
//   K_tile <= 256 terms fits [-32768..32767] (256 * 64 = 16,384 <= 32,767).

`timescale 1ns/1ps

module conventional_centered_mac_int4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,              // 4-bit quantized weight [0..15]
    input  logic [3:0]  x_in,              // 4-bit quantized activation [0..15]
    input  logic signed [15:0] acc_in,     // 16-bit accumulation running sum (wraparound semantics)
    output logic signed [15:0] acc_out,    // 16-bit accumulated output (wraparound semantics)
    output logic        valid_out,
    output logic        zero_bypass_flag,  // High when multiplier inputs are clamped to zero (w_c==0 || x_c==0)
    output logic        unit_bypass_flag,  // High when multiplier bypassed (|w_c|==1 || |x_c|==1)
    output logic        active_mult_flag   // High when full 4x4 signed multiplier toggles
);

    // Pipeline Stage 1: Input registers
    logic [3:0]  w_r, x_r;
    logic signed [15:0] acc_r;
    logic        vld_r;

    // Centered signed operands: range [-8 .. +7] (4-bit 2's complement)
    // Offset-binary centering: inverting bit 3 maps 0->-8, 7->-1, 8->0, 9->+1, 15->+7.
    logic signed [3:0] w_c;
    logic signed [3:0] x_c;

    assign w_c = {~w_r[3], w_r[2:0]};
    assign x_c = {~x_r[3], x_r[2:0]};

    // Path classification
    logic is_zero_bypass;
    logic is_unit_bypass;
    logic is_active_mult;

    assign is_zero_bypass = (w_c == 4'sd0) || (x_c == 4'sd0);
    assign is_unit_bypass = !is_zero_bypass && ((w_c == 4'sd1) || (w_c == -4'sd1) || (x_c == 4'sd1) || (x_c == -4'sd1));
    assign is_active_mult = !is_zero_bypass && !is_unit_bypass;

    // Unit-bypass selection: avoids multiplication via mux/negation
    // Operands must be sign-extended before negation because -(-8) = +8 requires 5 bits in 2's complement.
    // Inputs (0, 7) and (7, 0) produce w_c = -8, x_c = -1 (or vice versa), whose product +8 requires 5 bits.
    logic signed [4:0] w_c_ext, x_c_ext;
    assign w_c_ext = $signed({{1{w_c[3]}}, w_c});
    assign x_c_ext = $signed({{1{x_c[3]}}, x_c});

    logic signed [4:0] unit_residual;
    always_comb begin
        if (w_c == 4'sd1)       unit_residual = x_c_ext;
        else if (w_c == -4'sd1) unit_residual = -x_c_ext;
        else if (x_c == 4'sd1)  unit_residual = w_c_ext;
        else if (x_c == -4'sd1) unit_residual = -w_c_ext;
        else                    unit_residual = 5'sd0;
    end

    // Full 4x4 signed multiplier core (enabled ONLY when is_active_mult is true)
    logic signed [3:0] mult_a, mult_b;
    logic signed [7:0] mult_out;
    assign mult_a = is_active_mult ? w_c : 4'sd0;
    assign mult_b = is_active_mult ? x_c : 4'sd0;
    assign mult_out = mult_a * mult_b;

    // Product selection multiplexer
    logic signed [7:0] centered_product;
    always_comb begin
        if (is_zero_bypass) begin
            centered_product = 8'sd0;
        end else if (is_unit_bypass) begin
            centered_product = $signed({{3{unit_residual[4]}}, unit_residual});
        end else begin
            centered_product = mult_out;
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
                acc_out          <= acc_r + $signed({{8{centered_product[7]}}, centered_product});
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
