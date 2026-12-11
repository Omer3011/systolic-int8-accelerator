// Simple dual-port RAM: one write port, one read port with registered output.
// Read-during-write to the same address returns the OLD data (read-first).
// Written so Yosys infers block RAM (ECP5 DP16KD / Xilinx RAMB). No reset on
// contents or read data, as in real block RAM. DEPTH must be a power of two.
module sram_sdp #(
    parameter int W     = 32,
    parameter int DEPTH = 256,
    parameter int AW    = $clog2(DEPTH)
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [W-1:0]  wdata,
    input  logic          re,
    input  logic [AW-1:0] raddr,
    output logic [W-1:0]  rdata
);
    logic [W-1:0] mem [DEPTH];

    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (re) rdata <= mem[raddr];
    end
endmodule
