// Weight-stationary systolic core: input skew -> ROWS x COLS PE grid -> output deskew.
// Timing contract: docs/spec.md section 3 (executable model: model/cycle_model.py).
//   * activation row presented at edge n appears on out_c after edge n + ROWS + COLS - 1
//   * weight load: w_load for ROWS edges with rows W[ROWS-1] ... W[0]
module systolic_core #(
    parameter int ROWS   = 4,
    parameter int COLS   = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                   clk,
    input  logic                   rst,
    input  logic                   in_valid,
    input  logic [ROWS*DATA_W-1:0] in_a,
    input  logic                   w_load,
    input  logic [COLS*DATA_W-1:0] w_row,
    output logic                   out_valid,
    output logic [COLS*ACC_W-1:0]  out_c
);
    // Grid interconnect. Index [k][j] = signals leaving PE(k, j).
    // a_q of the last column and w_q of the last row drive nothing by design.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [DATA_W-1:0] a_q [ROWS][COLS];
    logic [DATA_W-1:0] w_q [ROWS][COLS];
    /* verilator lint_on UNUSEDSIGNAL */
    logic              v_q [ROWS][COLS];
    logic [ACC_W-1:0]  p_q [ROWS][COLS];

    // Skewed row inputs feeding column 0 (valid travels with the data).
    logic [DATA_W-1:0] sk_a [ROWS];
    logic              sk_v [ROWS];

    genvar k, j;
    generate
        for (k = 0; k < ROWS; k++) begin : g_skew
            logic [DATA_W:0] sk_q;
            delay_line #(.W(DATA_W + 1), .DEPTH(k)) u_skew (
                .clk(clk), .rst(rst),
                .d({in_valid, in_a[k*DATA_W +: DATA_W]}),
                .q(sk_q)
            );
            assign sk_v[k] = sk_q[DATA_W];
            assign sk_a[k] = sk_q[DATA_W-1:0];
        end

        for (k = 0; k < ROWS; k++) begin : g_row
            for (j = 0; j < COLS; j++) begin : g_col
                logic [DATA_W-1:0] a_i, w_i;
                logic              v_i;
                logic [ACC_W-1:0]  p_i;

                if (j == 0) begin : g_left
                    assign a_i = sk_a[k];
                    assign v_i = sk_v[k];
                end else begin : g_inner_h
                    assign a_i = a_q[k][j-1];
                    assign v_i = v_q[k][j-1];
                end

                if (k == 0) begin : g_top
                    assign p_i = '0;
                    assign w_i = w_row[j*DATA_W +: DATA_W];
                end else begin : g_inner_v
                    assign p_i = p_q[k-1][j];
                    assign w_i = w_q[k-1][j];
                end

                pe #(.DATA_W(DATA_W), .ACC_W(ACC_W)) u_pe (
                    .clk(clk), .rst(rst),
                    .a_in(a_i), .v_in(v_i), .a_out(a_q[k][j]), .v_out(v_q[k][j]),
                    .p_in(p_i), .p_out(p_q[k][j]),
                    .w_load(w_load), .w_in(w_i), .w_out(w_q[k][j])
                );
            end
        end

        for (j = 0; j < COLS; j++) begin : g_deskew
            delay_line #(.W(ACC_W), .DEPTH(COLS - 1 - j)) u_deskew (
                .clk(clk), .rst(rst),
                .d(p_q[ROWS-1][j]),
                .q(out_c[j*ACC_W +: ACC_W])
            );
        end
    endgenerate

    // The bottom-right PE's wavefront is the one aligned with the deskewed row.
    assign out_valid = v_q[ROWS-1][COLS-1];
endmodule
