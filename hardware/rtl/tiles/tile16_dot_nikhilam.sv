`timescale 1ns/1ps
module tile16_dot_nikhilam (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [63:0] w_vec,
    input  logic [63:0] x_vec,
    input  logic signed [15:0] acc_in,
    output logic signed [15:0] acc_out,
    output logic        valid_out
);
    logic [63:0] w_r, x_r;
    logic signed [15:0] acc_r;
    logic vld_r;

    logic signed [11:0] dot_sum;
    always_comb begin
        dot_sum = 12'sd0;
        for (int i = 0; i < 16; i++) begin
            logic signed [3:0] wc, xc, mult_a, mult_b;
            logic signed [4:0] wc_ext, xc_ext, unit_res;
            logic signed [7:0] mult_out, lane_prod;
            logic is_zero, is_unit, is_active;
            wc = {~w_r[4*i + 3], w_r[4*i +: 3]};
            xc = {~x_r[4*i + 3], x_r[4*i +: 3]};
            is_zero = (wc == 4'sd0) || (xc == 4'sd0);
            is_unit = !is_zero && ((wc == 4'sd1) || (wc == -4'sd1) || (xc == 4'sd1) || (xc == -4'sd1));
            is_active = !is_zero && !is_unit;

            mult_a = is_active ? wc : 4'sd0;
            mult_b = is_active ? xc : 4'sd0;
            mult_out = mult_a * mult_b;

            wc_ext = {wc[3], wc};
            xc_ext = {xc[3], xc};
            if (wc == 4'sd1)       unit_res = xc_ext;
            else if (wc == -4'sd1) unit_res = -xc_ext;
            else if (xc == 4'sd1)  unit_res = wc_ext;
            else if (xc == -4'sd1) unit_res = -wc_ext;
            else                   unit_res = 5'sd0;

            if (is_zero)      lane_prod = 8'sd0;
            else if (is_unit) lane_prod = {{3{unit_res[4]}}, unit_res};
            else              lane_prod = mult_out;

            dot_sum = dot_sum + {{4{lane_prod[7]}}, lane_prod};
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_r <= 64'd0;
            x_r <= 64'd0;
            acc_r <= 16'sd0;
            vld_r <= 1'b0;
            acc_out <= 16'sd0;
            valid_out <= 1'b0;
        end else begin
            w_r <= w_vec;
            x_r <= x_vec;
            acc_r <= acc_in;
            vld_r <= valid_in;
            if (vld_r) begin
                acc_out <= acc_r + {{4{dot_sum[11]}}, dot_sum};
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end
endmodule
