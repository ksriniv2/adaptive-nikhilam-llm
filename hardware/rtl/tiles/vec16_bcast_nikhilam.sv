`timescale 1ns/1ps
module vec16_bcast_nikhilam (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [63:0] w_vec,
    input  logic [3:0]  x_in,
    output logic signed [255:0] acc_out,
    output logic        valid_out
);
    logic [63:0] w_r;
    logic [3:0]  x_r;
    logic        vld_r;

    // Early input-stage detector on shared scalar activation x_in (amortized over 16 lanes)
    logic x_in_zero;
    assign x_in_zero = (x_in == 4'd8);

    logic x_is_zero, x_is_unit;
    logic signed [3:0] xc;
    assign xc = {~x_r[3], x_r[2:0]};
    assign x_is_zero = (xc == 4'sd0);
    assign x_is_unit = (xc == 4'sd1) || (xc == -4'sd1);

    logic signed [255:0] next_acc;
    always_comb begin
        for (int i = 0; i < 16; i++) begin
            logic signed [3:0] wc, mult_a, mult_b;
            logic signed [4:0] wc_ext, xc_ext, unit_res;
            logic signed [7:0] mult_out, lane_prod;
            logic is_zero, is_unit, is_active;
            logic signed [15:0] cur_a, sum_a;

            wc = {~w_r[4*i + 3], w_r[4*i +: 3]};
            is_zero = x_is_zero || (wc == 4'sd0);
            is_unit = !is_zero && (x_is_unit || (wc == 4'sd1) || (wc == -4'sd1));
            is_active = !is_zero && !is_unit;

            mult_a = is_active ? wc : 4'sd0;
            mult_b = is_active ? xc : 4'sd0;
            mult_out = mult_a * mult_b;

            wc_ext = {wc[3], wc};
            xc_ext = {xc[3], xc};
            if (xc == 4'sd1)       unit_res = wc_ext;
            else if (xc == -4'sd1) unit_res = -wc_ext;
            else if (wc == 4'sd1)  unit_res = xc_ext;
            else if (wc == -4'sd1) unit_res = -xc_ext;
            else                   unit_res = 5'sd0;

            if (is_zero)      lane_prod = 8'sd0;
            else if (is_unit) lane_prod = {{3{unit_res[4]}}, unit_res};
            else              lane_prod = mult_out;

            cur_a = acc_out[16*i +: 16];
            sum_a = cur_a + {{8{lane_prod[7]}}, lane_prod};
            next_acc[16*i +: 16] = sum_a;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_r <= 64'd0;
            x_r <= 4'd0;
            vld_r <= 1'b0;
            acc_out <= 256'd0;
            valid_out <= 1'b0;
        end else begin
            // Hold weights & skip accumulator update when shared activation is exact zero (x_in==8)
            if (valid_in && !x_in_zero) begin
                w_r <= w_vec;
            end
            x_r <= x_in;
            vld_r <= valid_in;
            if (vld_r) begin
                if (!x_is_zero) begin
                    acc_out <= next_acc;
                end
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end
endmodule
