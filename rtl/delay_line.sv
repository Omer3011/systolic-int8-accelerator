// DEPTH-stage register pipeline; DEPTH == 0 is a wire.
// Used for the input skew (row k: DEPTH=k) and output deskew (col j: DEPTH=C-1-j).
module delay_line #(
    parameter int W     = 8,
    parameter int DEPTH = 1
) (
    input  logic         clk,
    input  logic         rst,
    input  logic [W-1:0] d,
    output logic [W-1:0] q
);
    generate
        if (DEPTH == 0) begin : g_wire
            assign q = d;
            logic unused_clk_rst;  // clk/rst are unused for a zero-depth line
            assign unused_clk_rst = &{1'b0, clk, rst};
        end else begin : g_regs
            logic [W-1:0] stage [DEPTH];
            always_ff @(posedge clk) begin
                if (rst) begin
                    for (int i = 0; i < DEPTH; i++) stage[i] <= '0;
                end else begin
                    stage[0] <= d;
                    for (int i = 1; i < DEPTH; i++) stage[i] <= stage[i-1];
                end
            end
            assign q = stage[DEPTH-1];
        end
    endgenerate
endmodule
