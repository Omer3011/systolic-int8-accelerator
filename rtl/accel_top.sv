// INT8 GEMM accelerator top level (v1):
//   host word port (CSRs + buffer windows) -> ACT / WGT / ACC banked block RAMs
//   -> tile controller -> weight-stationary systolic_core -> INT32 accumulate (RMW).
// Timing contract: docs/spec.md section 4. Executable model: model/accel_model.py
// (every register here has a counterpart there; the testbench compares them each cycle).
// Host driver / address map: model/driver.py.
module accel_top #(
    parameter int ROWS      = 4,
    parameter int COLS      = 4,
    parameter int ACT_DEPTH = 1024,  // entries of ROWS x INT8   (power of two)
    parameter int W_DEPTH   = 1024,  // entries of COLS x INT8   (power of two, >= ROWS)
    parameter int ACC_DEPTH = 1024,  // entries of COLS x INT32  (power of two)
    parameter int HOST_AW   = 20     // word address; top 2 bits select the region
) (
    input  logic               clk,
    input  logic               rst,
    input  logic [HOST_AW-1:0] host_addr,
    input  logic [31:0]        host_wdata,
    input  logic               host_we,
    input  logic               host_re,
    output logic [31:0]        host_rdata,   // valid when host_rvalid (one edge after host_re)
    output logic               host_rvalid,
    output logic               busy,
    output logic               done
);
    localparam int DATA_W    = 8;
    localparam int ACC_W     = 32;
    localparam int CNT_W     = 16;
    localparam int OFF_W     = HOST_AW - 2;
    localparam int ACT_BANKS = (ROWS * DATA_W + 31) / 32;
    localparam int W_BANKS   = (COLS * DATA_W + 31) / 32;
    localparam int ACC_BANKS = COLS;
    localparam int ACT_BB    = $clog2(ACT_BANKS);
    localparam int W_BB      = $clog2(W_BANKS);
    localparam int ACC_BB    = $clog2(ACC_BANKS);
    localparam int ACT_PB    = 1 << ACT_BB;   // banks padded to a power of two (read mux)
    localparam int W_PB      = 1 << W_BB;
    localparam int ACC_PB    = 1 << ACC_BB;
    localparam int ACT_AW    = $clog2(ACT_DEPTH);
    localparam int W_AW      = $clog2(W_DEPTH);
    localparam int ACC_AW    = $clog2(ACC_DEPTH);
    // Between tiles: earliest legal next weight load. After the last tile: until the last ACC write.
    localparam int DRAIN_MID  = (ROWS + COLS > 2) ? ROWS + COLS - 2 : 1;
    localparam int DRAIN_LAST = ROWS + COLS + 1;

    localparam logic [1:0] REG_CSR = 2'd0, REG_ACT = 2'd1, REG_WGT = 2'd2, REG_ACC = 2'd3;
    localparam logic [1:0] S_IDLE = 2'd0, S_LOAD = 2'd1, S_STREAM = 2'd2, S_DRAIN = 2'd3;
    localparam logic [3:0] CSR_CTRL = 4'd0, CSR_M = 4'd1, CSR_KT = 4'd2, CSR_NT = 4'd3,
                           CSR_PERF_CYCLES = 4'd4, CSR_PERF_ACTIVE = 4'd5, CSR_ID = 4'd6,
                           CSR_ACT_DEPTH = 4'd7, CSR_W_DEPTH = 4'd8, CSR_ACC_DEPTH = 4'd9;

    // ------------------------------------------------------------------ host decode
    logic [1:0]       h_region;
    logic [OFF_W-1:0] h_off;
    assign h_region = host_addr[HOST_AW-1 -: 2];
    assign h_off    = host_addr[OFF_W-1:0];

    // Upper offset bits beyond each buffer's depth are ignored (the driver checks capacity).
    /* verilator lint_off UNUSEDSIGNAL */
    logic [OFF_W-1:0] act_h_ent, wgt_h_ent, acc_h_ent, act_h_bank, wgt_h_bank, acc_h_bank;
    /* verilator lint_on UNUSEDSIGNAL */
    assign act_h_ent  = h_off >> ACT_BB;
    assign wgt_h_ent  = h_off >> W_BB;
    assign acc_h_ent  = h_off >> ACC_BB;
    assign act_h_bank = h_off & OFF_W'((1 << ACT_BB) - 1);
    assign wgt_h_bank = h_off & OFF_W'((1 << W_BB) - 1);
    assign acc_h_bank = h_off & OFF_W'((1 << ACC_BB) - 1);

    logic [1:0]       state;
    logic             start_req, mem_wr_ok;
    assign busy      = (state != S_IDLE);
    assign mem_wr_ok = host_we && !busy;
    assign start_req = host_we && !busy && h_region == REG_CSR && h_off[3:0] == CSR_CTRL && host_wdata[0];

    // ------------------------------------------------------------------ CSRs
    logic [CNT_W-1:0] reg_m, reg_kt, reg_nt;
    logic [31:0]      perf_cycles, perf_active;
    always_ff @(posedge clk) begin
        if (rst) begin
            reg_m  <= '0;
            reg_kt <= '0;
            reg_nt <= '0;
        end else if (host_we && !busy && h_region == REG_CSR) begin
            case (h_off[3:0])
                CSR_M:   reg_m  <= host_wdata[CNT_W-1:0];
                CSR_KT:  reg_kt <= host_wdata[CNT_W-1:0];
                CSR_NT:  reg_nt <= host_wdata[CNT_W-1:0];
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------ controller
    logic [CNT_W-1:0]  cnt, k_t, n_t;
    logic [ACT_AW-1:0] act_base;
    logic [W_AW-1:0]   w_base;
    logic              core_in_valid, core_w_load;
    logic              last_tile, zero_job, drain_end;
    assign last_tile = (k_t == reg_kt - 1'b1) && (n_t == reg_nt - 1'b1);
    assign zero_job  = (reg_m == '0) || (reg_kt == '0) || (reg_nt == '0);
    assign drain_end = last_tile ? (cnt == CNT_W'(DRAIN_LAST - 1)) : (cnt == CNT_W'(DRAIN_MID - 1));

    always_ff @(posedge clk) begin
        if (rst) begin
            state         <= S_IDLE;
            cnt           <= '0;
            k_t           <= '0;
            n_t           <= '0;
            act_base      <= '0;
            w_base        <= '0;
            done          <= 1'b0;
            core_in_valid <= 1'b0;
            core_w_load   <= 1'b0;
        end else begin
            // SRAM reads issued this edge reach the core one edge later, with these flags.
            core_in_valid <= (state == S_STREAM);
            core_w_load   <= (state == S_LOAD);
            case (state)
                S_IDLE: if (start_req) begin
                    done     <= zero_job;
                    cnt      <= '0;
                    k_t      <= '0;
                    n_t      <= '0;
                    act_base <= '0;
                    w_base   <= '0;
                    if (!zero_job) state <= S_LOAD;
                end
                S_LOAD: if (cnt == CNT_W'(ROWS - 1)) begin
                    state <= S_STREAM;
                    cnt   <= '0;
                end else cnt <= cnt + 1'b1;
                S_STREAM: if (cnt == reg_m - 1'b1) begin
                    state <= S_DRAIN;
                    cnt   <= '0;
                end else cnt <= cnt + 1'b1;
                default: if (drain_end) begin  // S_DRAIN
                    cnt <= '0;
                    if (last_tile) begin
                        state <= S_IDLE;
                        done  <= 1'b1;
                    end else begin
                        state  <= S_LOAD;
                        w_base <= w_base + W_AW'(ROWS);
                        if (k_t == reg_kt - 1'b1) begin
                            k_t      <= '0;
                            n_t      <= n_t + 1'b1;
                            act_base <= '0;
                        end else begin
                            k_t      <= k_t + 1'b1;
                            act_base <= act_base + ACT_AW'(reg_m);
                        end
                    end
                end else cnt <= cnt + 1'b1;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            perf_cycles <= '0;
            perf_active <= '0;
        end else if (start_req) begin
            perf_cycles <= '0;
            perf_active <= '0;
        end else begin
            if (busy)          perf_cycles <= perf_cycles + 1'b1;
            if (core_in_valid) perf_active <= perf_active + 1'b1;
        end
    end

    // ------------------------------------------------------------------ buffers
    /* verilator lint_off UNUSEDSIGNAL */  // padding banks / bits above ROWS*8, COLS*8
    logic [ACT_PB*32-1:0] act_rdata;
    logic [W_PB*32-1:0]   wgt_rdata;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [ACC_PB*32-1:0] acc_rdata;

    logic              act_re, wgt_re, acc_re, acc_we;
    logic [ACT_AW-1:0] act_raddr;
    logic [W_AW-1:0]   wgt_raddr;
    logic [ACC_AW-1:0] acc_raddr;
    logic [COLS*ACC_W-1:0] acc_wdata;

    // Output-side row tracking (consumes core rows in order; independent of the issue side).
    logic [CNT_W-1:0]  out_m, out_k;
    logic [ACC_AW-1:0] out_base;
    logic              core_out_valid;
    logic [COLS*ACC_W-1:0] core_out_c;
    logic              s1_valid, s1_first;
    logic [ACC_AW-1:0] s1_addr;
    logic [COLS*ACC_W-1:0] s1_row;

    // Read ports: controller while busy, host while idle.
    assign act_re    = busy ? (state == S_STREAM) : (host_re && h_region == REG_ACT);
    assign act_raddr = busy ? act_base + ACT_AW'(cnt) : act_h_ent[ACT_AW-1:0];
    assign wgt_re    = busy ? (state == S_LOAD) : (host_re && h_region == REG_WGT);
    assign wgt_raddr = busy ? w_base + W_AW'(ROWS - 1) - W_AW'(cnt) : wgt_h_ent[W_AW-1:0];
    assign acc_re    = busy ? core_out_valid : (host_re && h_region == REG_ACC);
    assign acc_raddr = busy ? out_base + ACC_AW'(out_m) : acc_h_ent[ACC_AW-1:0];
    assign acc_we    = s1_valid;

    genvar b;
    generate
        for (b = 0; b < ACT_PB; b++) begin : g_act
            if (b < ACT_BANKS) begin : g_bank
                sram_sdp #(.W(32), .DEPTH(ACT_DEPTH)) u_ram (
                    .clk(clk),
                    .we(mem_wr_ok && h_region == REG_ACT && act_h_bank == OFF_W'(b)),
                    .waddr(act_h_ent[ACT_AW-1:0]), .wdata(host_wdata),
                    .re(act_re), .raddr(act_raddr), .rdata(act_rdata[b*32 +: 32]));
            end else begin : g_pad
                assign act_rdata[b*32 +: 32] = '0;
            end
        end
        for (b = 0; b < W_PB; b++) begin : g_wgt
            if (b < W_BANKS) begin : g_bank
                sram_sdp #(.W(32), .DEPTH(W_DEPTH)) u_ram (
                    .clk(clk),
                    .we(mem_wr_ok && h_region == REG_WGT && wgt_h_bank == OFF_W'(b)),
                    .waddr(wgt_h_ent[W_AW-1:0]), .wdata(host_wdata),
                    .re(wgt_re), .raddr(wgt_raddr), .rdata(wgt_rdata[b*32 +: 32]));
            end else begin : g_pad
                assign wgt_rdata[b*32 +: 32] = '0;
            end
        end
        for (b = 0; b < ACC_PB; b++) begin : g_acc
            if (b < ACC_BANKS) begin : g_bank
                // acc[n*M+m] = (k == 0 ? 0 : acc[n*M+m]) + row, 32-bit wrap
                assign acc_wdata[b*ACC_W +: ACC_W] =
                    (s1_first ? '0 : acc_rdata[b*32 +: 32]) + s1_row[b*ACC_W +: ACC_W];
                sram_sdp #(.W(32), .DEPTH(ACC_DEPTH)) u_ram (
                    .clk(clk),
                    .we(acc_we), .waddr(s1_addr), .wdata(acc_wdata[b*ACC_W +: ACC_W]),
                    .re(acc_re), .raddr(acc_raddr), .rdata(acc_rdata[b*32 +: 32]));
            end else begin : g_pad
                assign acc_rdata[b*32 +: 32] = '0;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ core
    systolic_core #(.ROWS(ROWS), .COLS(COLS), .DATA_W(DATA_W), .ACC_W(ACC_W)) u_core (
        .clk(clk), .rst(rst),
        .in_valid(core_in_valid), .in_a(act_rdata[ROWS*DATA_W-1:0]),
        .w_load(core_w_load), .w_row(wgt_rdata[COLS*DATA_W-1:0]),
        .out_valid(core_out_valid), .out_c(core_out_c));

    // ------------------------------------------------------------------ accumulate pipeline
    always_ff @(posedge clk) begin
        if (rst) begin
            out_m    <= '0;
            out_k    <= '0;
            out_base <= '0;
            s1_valid <= 1'b0;
            s1_first <= 1'b0;
            s1_addr  <= '0;
        end else begin
            s1_valid <= core_out_valid;
            s1_first <= (out_k == '0);
            s1_addr  <= out_base + ACC_AW'(out_m);
            if (start_req) begin
                out_m    <= '0;
                out_k    <= '0;
                out_base <= '0;
            end else if (core_out_valid) begin
                if (out_m == reg_m - 1'b1) begin
                    out_m <= '0;
                    if (out_k == reg_kt - 1'b1) begin
                        out_k    <= '0;
                        out_base <= out_base + ACC_AW'(reg_m);
                    end else out_k <= out_k + 1'b1;
                end else out_m <= out_m + 1'b1;
            end
        end
    end
    always_ff @(posedge clk) s1_row <= core_out_c;  // data only; qualified by s1_valid

    // ------------------------------------------------------------------ host read path
    logic [31:0] csr_val, rd_csr_q;
    logic [1:0]  rd_region_q;
    logic [7:0]  rd_bank_q;
    logic [3:0]  csr_idx;
    assign csr_idx = h_off[3:0];
    always_comb begin
        case (csr_idx)
            CSR_CTRL:        csr_val = {30'd0, done, busy};
            CSR_M:           csr_val = {16'd0, reg_m};
            CSR_KT:          csr_val = {16'd0, reg_kt};
            CSR_NT:          csr_val = {16'd0, reg_nt};
            CSR_PERF_CYCLES: csr_val = perf_cycles;
            CSR_PERF_ACTIVE: csr_val = perf_active;
            CSR_ID:          csr_val = {16'hA1CC, 8'(COLS), 8'(ROWS)};
            CSR_ACT_DEPTH:   csr_val = 32'(ACT_DEPTH);
            CSR_W_DEPTH:     csr_val = 32'(W_DEPTH);
            CSR_ACC_DEPTH:   csr_val = 32'(ACC_DEPTH);
            default:         csr_val = '0;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) host_rvalid <= 1'b0;
        else     host_rvalid <= host_re;
    end
    always_ff @(posedge clk) begin
        if (host_re) begin
            rd_region_q <= h_region;
            rd_csr_q    <= csr_val;
            case (h_region)
                REG_ACT: rd_bank_q <= 8'(act_h_bank);
                REG_WGT: rd_bank_q <= 8'(wgt_h_bank);
                REG_ACC: rd_bank_q <= 8'(acc_h_bank);
                default: rd_bank_q <= '0;
            endcase
        end
    end
    // Buffer reads are defined only when issued while idle (spec 4.2).
    always_comb begin
        case (rd_region_q)
            REG_ACT: host_rdata = 32'(act_rdata >> {rd_bank_q, 5'd0});
            REG_WGT: host_rdata = 32'(wgt_rdata >> {rd_bank_q, 5'd0});
            REG_ACC: host_rdata = 32'(acc_rdata >> {rd_bank_q, 5'd0});
            default: host_rdata = rd_csr_q;
        endcase
    end
endmodule
