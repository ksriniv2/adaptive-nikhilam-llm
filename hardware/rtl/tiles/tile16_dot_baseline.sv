`timescale 1ns/1ps
module tile16_dot_baseline (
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
            logic signed [3:0] wc, xc;
            logic signed [7:0] prod;
            wc = {~w_r[4*i + 3], w_r[4*i +: 3]};
            xc = {~x_r[4*i + 3], x_r[4*i +: 3]};
            prod = wc * xc;
            dot_sum = dot_sum + {{4{prod[7]}}, prod};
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
