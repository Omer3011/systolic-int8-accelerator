// Weight-stationary processing element (see docs/spec.md section 3).
//
//   a_reg <= a_in
//   v_reg <= v_in
//   p_reg <= v_in ? p_in + a_in*w_reg : 0      (ACC_W-bit two's-complement wrap)
//   w_reg <= w_load ? w_in : w_reg              (w_in = row above / top input)
//
// All outputs are registers. Synchronous active-high reset clears everything.
module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst,
    // activation (left -> right)
    input  logic signed [DATA_W-1:0] a_in,
    input  logic                     v_in,
    output logic signed [DATA_W-1:0] a_out,
    output logic                     v_out,
    // partial sum (top -> bottom)
    input  logic signed [ACC_W-1:0]  p_in,
    output logic signed [ACC_W-1:0]  p_out,
    // weight shift chain (top -> bottom)
    input  logic                     w_load,
    input  logic signed [DATA_W-1:0] w_in,
    output logic signed [DATA_W-1:0] w_out
);
    logic signed [2*DATA_W-1:0] prod;
    logic signed [ACC_W-1:0]    mac;

    // Exact product; sign-extend to accumulator width before the add.
    assign prod = a_in * w_out;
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
            if (w_load) w_out <= w_in;
        end
    end
endmodule
