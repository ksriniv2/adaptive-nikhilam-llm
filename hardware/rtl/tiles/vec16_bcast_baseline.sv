`timescale 1ns/1ps
module vec16_bcast_baseline (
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

    logic signed [255:0] next_acc;
    always_comb begin
        logic signed [3:0] xc;
        xc = {~x_r[3], x_r[2:0]};
        for (int i = 0; i < 16; i++) begin
            logic signed [3:0] wc;
            logic signed [7:0] prod;
            logic signed [15:0] cur_a, sum_a;
            wc = {~w_r[4*i + 3], w_r[4*i +: 3]};
            prod = wc * xc;
            cur_a = acc_out[16*i +: 16];
            sum_a = cur_a + {{8{prod[7]}}, prod};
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
            w_r <= w_vec;
            x_r <= x_in;
            vld_r <= valid_in;
            if (vld_r) begin
                acc_out <= next_acc;
                valid_out <= 1'b1;
            end else begin
                valid_out <= 1'b0;
            end
        end
    end
endmodule
