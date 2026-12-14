// Weight-stationary processing element (see docs/spec.md section 3).
//
//   a_reg  <= a_in
//   v_reg  <= v_in
//   p_reg  <= v_in ? p_in + a_in*w_cur : 0       (ACC_W-bit two's-complement wrap)
//   w[b]   <= (w_load && w_bank == b) ? w_in[b] : w[b]    (w_in[b] = bank b of the PE above / top input)
//
// WBANKS = 1: one weight register (v1), w_cur = w[0]; t_in / w_bank / w1_in are ignored and
//   t_out, w1_out read 0.
// WBANKS = 2: double-buffered weights. A tile's weights are shifted into one bank while
//   activations tagged with the other bank keep computing (weight double-buffering).
//   t_in is the bank tag of the activation arriving on the NEXT edge (it runs one cycle
//   ahead of a_in/v_in), so the selected weight is registered and the bank mux is off the
//   multiplier path:
//     t_reg <= t_in
//     w_cur <= t_in ? w_next[1] : w_next[0]   (w_next = the bank values after this edge)
// All outputs are registers. Synchronous active-high reset clears everything.
module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32,
    parameter int WBANKS = 1
) (
    input  logic                     clk,
    input  logic                     rst,
    // activation (left -> right)
    input  logic signed [DATA_W-1:0] a_in,
    input  logic                     v_in,
    input  logic                     t_in,
    output logic signed [DATA_W-1:0] a_out,
    output logic                     v_out,
    output logic                     t_out,
    // partial sum (top -> bottom)
    input  logic signed [ACC_W-1:0]  p_in,
    output logic signed [ACC_W-1:0]  p_out,
    // weight shift chains (top -> bottom), one per bank
    input  logic                     w_load,
    input  logic                     w_bank,
    input  logic signed [DATA_W-1:0] w_in,
    input  logic signed [DATA_W-1:0] w1_in,
    output logic signed [DATA_W-1:0] w_out,
    output logic signed [DATA_W-1:0] w1_out
);
    logic signed [DATA_W-1:0]   w_sel;   // weight multiplied this cycle
    logic signed [2*DATA_W-1:0] prod;
    logic signed [ACC_W-1:0]    mac;

    generate
        if (WBANKS == 2) begin : g_dbuf
            logic signed [DATA_W-1:0] w0_nxt, w1_nxt, w_cur;
            assign w0_nxt = (w_load && !w_bank) ? w_in  : w_out;
            assign w1_nxt = (w_load &&  w_bank) ? w1_in : w1_out;
            assign w_sel  = w_cur;
            always_ff @(posedge clk) begin
                if (rst) begin
                    t_out  <= 1'b0;
                    w1_out <= '0;
                    w_cur  <= '0;
                end else begin
                    t_out  <= t_in;
                    w1_out <= w1_nxt;
                    w_cur  <= t_in ? w1_nxt : w0_nxt;
                end
            end
        end else begin : g_single
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused;
            assign unused = t_in ^ w_bank ^ (^w1_in);
            /* verilator lint_on UNUSEDSIGNAL */
            assign w_sel  = w_out;
            assign t_out  = 1'b0;
            assign w1_out = '0;
        end
    endgenerate

    // Exact product; sign-extend to accumulator width before the add.
    assign prod = a_in * w_sel;
    assign mac  = p_in + ACC_W'(prod);

    always_ff @(posedge clk) begin
        if (rst) begin
            a_out <= '0;
            v_out <= 1'b0;
            p_out <= '0;
            w_out <= '0;
        end else begin
            a_out <= a_in;
            v_out <= v_in;
            p_out <= v_in ? mac : '0;
            if (w_load && (WBANKS == 1 || !w_bank)) w_out <= w_in;
        end
    end
endmodule
