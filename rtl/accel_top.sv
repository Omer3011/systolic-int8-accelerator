// INT8 GEMM accelerator top level:
//   host word port (CSRs + buffer windows) -> ACT / WGT / ACC banked block RAMs
//   -> tile controller (weight-load engine + activation-stream engine)
//   -> weight-stationary systolic_core -> INT32 accumulate (RMW).
// DBUF = 1: double-buffered weights; tile t+1's weights load into the other PE weight bank
//           while tile t streams (DBUF = 0 reproduces the v1 load/stream/drain schedule).
// PIPE_IN = 1: one register stage between the buffer read data and the core (Fmax).
// Timing contract: docs/spec.md section 4. Executable model: model/accel_model.py
// (every register here has a counterpart there; the testbench compares them each cycle).
// Host driver / address map: model/driver.py.
module accel_top #(
    parameter int ROWS      = 4,
    parameter int COLS      = 4,
    parameter int ACT_DEPTH = 1024,  // entries of ROWS x INT8   (power of two)
    parameter int W_DEPTH   = 1024,  // entries of COLS x INT8   (power of two, >= ROWS)
    parameter int ACC_DEPTH = 1024,  // entries of COLS x INT32  (power of two)
    parameter int HOST_AW   = 20,    // word address; top 2 bits select the region
    parameter int DBUF      = 1,     // 1: double-buffered weights
    parameter int PIPE_IN   = 1      // 1: register stage on the core inputs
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
    localparam int NB        = (DBUF != 0) ? 2 : 1;   // PE weight banks
    // After a tile's last row is issued: edges until its weight bank may be reloaded.
    // After the last tile: edges until the last ACC write (done rises on that edge).
    localparam int DRAIN_MID  = (ROWS + COLS > 2) ? ROWS + COLS - 2 : 1;
    localparam int DRAIN_LAST = ROWS + COLS + 1 + PIPE_IN;

    localparam logic [1:0] REG_CSR = 2'd0, REG_ACT = 2'd1, REG_WGT = 2'd2, REG_ACC = 2'd3;
    localparam logic [3:0] CSR_CTRL = 4'd0, CSR_M = 4'd1, CSR_KT = 4'd2, CSR_NT = 4'd3,
                           CSR_PERF_CYCLES = 4'd4, CSR_PERF_ACTIVE = 4'd5, CSR_ID = 4'd6,
                           CSR_ACT_DEPTH = 4'd7, CSR_W_DEPTH = 4'd8, CSR_ACC_DEPTH = 4'd9,
                           CSR_FEATURES = 4'd10;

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

    logic             start_req, mem_wr_ok;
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
    // Tiles run in order t = (n, k), k fastest. Tile t uses PE weight bank t % NB.
    //   load engine  : reads tile t's R weight rows (last row first) into bank t % NB
    //   stream engine: reads tile t's M activation rows, tagged with bank t % NB
    // A load of tile t may start when tile t-NB has finished streaming and DRAIN_MID edges
    // have passed (no activation using that bank is left in the array); a stream of tile t
    // may start once its load has issued its last row. The model (model/accel_model.py)
    // and the cycle recurrence (model/driver.py accel_job_cycles) describe the same schedule.
    logic             l_on, s_on, l_all, s_all, fin_on, l_bank, s_bank;
    logic [CNT_W-1:0] l_cnt, s_cnt, fin_cnt, l_k, l_n, s_k, s_n;
    logic [1:0]       inflight, ready;      // loads started - streams finished / loads done - streams started
    logic [CNT_W-1:0] dcnt [NB];            // per bank: edges until it may be reloaded (<= 1: free)
    logic [ACT_AW-1:0] act_base;
    logic [W_AW-1:0]   w_base;
    logic             zero_job, l_last_row, l_last_tile, s_last_row, s_last_tile, w_ready;
    logic             l_go_cont, l_go_idle, s_go_cont, s_go_idle;
    logic             c1_in_valid, c1_in_tag, c1_w_load, c1_w_bank;   // aligned with SRAM read data
    logic             core_in_valid, core_in_tag, core_w_load, core_w_bank;

    assign zero_job    = (reg_m == '0) || (reg_kt == '0) || (reg_nt == '0);
    assign l_last_row  = l_on && (l_cnt == CNT_W'(ROWS - 1));
    assign l_last_tile = (l_k == reg_kt - 1'b1) && (l_n == reg_nt - 1'b1);
    assign s_last_row  = s_on && (s_cnt == reg_m - 1'b1);
    assign s_last_tile = (s_k == reg_kt - 1'b1) && (s_n == reg_nt - 1'b1);
    assign w_ready     = (ready != 2'd0) || l_last_row;
    // next load: continue straight on from the current one, or start from idle
    assign l_go_cont = l_last_row && !l_last_tile && (inflight < 2'(NB)) && (dcnt[NB == 2 ? ~l_bank : 1'b0] <= 1);
    assign l_go_idle = busy && !l_on && !l_all && (inflight < 2'(NB)) && (dcnt[l_bank] <= 1);
    // next stream: back-to-back (not for M == 1: the ACC read-modify-write needs two edges)
    assign s_go_cont = s_last_row && !s_last_tile && (reg_m != 1) && w_ready;
    assign s_go_idle = busy && !s_on && !s_all && w_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            busy     <= 1'b0;
            done     <= 1'b0;
            l_on     <= 1'b0;
            s_on     <= 1'b0;
            l_all    <= 1'b0;
            s_all    <= 1'b0;
            fin_on   <= 1'b0;
            l_bank   <= 1'b0;
            s_bank   <= 1'b0;
            l_cnt    <= '0;
            s_cnt    <= '0;
            fin_cnt  <= '0;
            l_k      <= '0;
            l_n      <= '0;
            s_k      <= '0;
            s_n      <= '0;
            inflight <= '0;
            ready    <= '0;
            act_base <= '0;
            w_base   <= '0;
            for (int b = 0; b < NB; b++) dcnt[b] <= '0;
        end else if (!busy) begin
            if (start_req) begin
                done     <= zero_job;
                busy     <= !zero_job;
                l_on     <= !zero_job;   // tile 0's load starts on the next edge
                inflight <= zero_job ? 2'd0 : 2'd1;
                s_on     <= 1'b0;
                l_all    <= 1'b0;
                s_all    <= 1'b0;
                fin_on   <= 1'b0;
                l_bank   <= 1'b0;
                s_bank   <= 1'b0;
                l_cnt    <= '0;
                s_cnt    <= '0;
                fin_cnt  <= '0;
                l_k      <= '0;
                l_n      <= '0;
                s_k      <= '0;
                s_n      <= '0;
                ready    <= '0;
                act_base <= '0;
                w_base   <= '0;
                for (int b = 0; b < NB; b++) dcnt[b] <= '0;
            end
        end else begin
            // ---- load engine
            if (l_on) begin
                if (l_last_row) begin
                    w_base <= w_base + W_AW'(ROWS);
                    l_bank <= (NB == 2) ? ~l_bank : 1'b0;
                    if (l_k == reg_kt - 1'b1) begin
                        l_k <= '0;
                        l_n <= l_n + 1'b1;
                    end else l_k <= l_k + 1'b1;
                    l_cnt <= '0;
                    l_on  <= l_go_cont;
                    if (l_last_tile) l_all <= 1'b1;
                end else l_cnt <= l_cnt + 1'b1;
            end else if (l_go_idle) begin
                l_on  <= 1'b1;
                l_cnt <= '0;
            end
            // ---- stream engine
            if (s_on) begin
                if (s_last_row) begin
                    s_bank <= (NB == 2) ? ~s_bank : 1'b0;
                    if (s_k == reg_kt - 1'b1) begin
                        s_k      <= '0;
                        s_n      <= s_n + 1'b1;
                        act_base <= '0;
                    end else begin
                        s_k      <= s_k + 1'b1;
                        act_base <= act_base + ACT_AW'(reg_m);
                    end
                    s_cnt <= '0;
                    s_on  <= s_go_cont;
                    if (s_last_tile) begin
                        s_all   <= 1'b1;
                        fin_on  <= 1'b1;
                        fin_cnt <= '0;
                    end
                end else s_cnt <= s_cnt + 1'b1;
            end else if (s_go_idle) begin
                s_on  <= 1'b1;
                s_cnt <= '0;
            end
            // ---- bank-free counters
            for (int b = 0; b < NB; b++) begin
                if (s_last_row && s_bank == 1'(b)) dcnt[b] <= CNT_W'(DRAIN_MID);
                else if (dcnt[b] != '0)            dcnt[b] <= dcnt[b] - 1'b1;
            end
            // ---- bookkeeping: tiles between the two engines
            inflight <= inflight + 2'(l_go_cont || l_go_idle) - 2'(s_last_row);
            ready    <= ready + 2'(l_last_row) - 2'(s_go_cont || s_go_idle);
            // ---- final drain: done rises with the last ACC write
            if (fin_on) begin
                if (fin_cnt == CNT_W'(DRAIN_LAST - 1)) begin
                    fin_on <= 1'b0;
                    busy   <= 1'b0;
                    done   <= 1'b1;
                end else fin_cnt <= fin_cnt + 1'b1;
            end
        end
    end

    // SRAM reads issued this edge reach the core one edge later (two with PIPE_IN), with these flags.
    always_ff @(posedge clk) begin
        if (rst) begin
            c1_in_valid <= 1'b0;
            c1_in_tag   <= 1'b0;
            c1_w_load   <= 1'b0;
            c1_w_bank   <= 1'b0;
        end else begin
            c1_in_valid <= s_on;
            c1_in_tag   <= s_bank;
            c1_w_load   <= l_on;
            c1_w_bank   <= l_bank;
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
    assign act_re    = busy ? s_on : (host_re && h_region == REG_ACT);
    assign act_raddr = busy ? act_base + ACT_AW'(s_cnt) : act_h_ent[ACT_AW-1:0];
    assign wgt_re    = busy ? l_on : (host_re && h_region == REG_WGT);
    assign wgt_raddr = busy ? w_base + W_AW'(ROWS - 1) - W_AW'(l_cnt) : wgt_h_ent[W_AW-1:0];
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

    // ------------------------------------------------------------------ core (+ optional input stage)
    logic [ROWS*DATA_W-1:0] core_in_a;
    logic [COLS*DATA_W-1:0] core_w_row;
    generate
        // The core takes in_tag one edge early (rtl/systolic_core.sv): it is the flag stage
        // one before in_valid.
        if (PIPE_IN != 0) begin : g_pipe_in
            assign core_in_tag = c1_in_tag;
            always_ff @(posedge clk) begin
                if (rst) begin
                    core_in_valid <= 1'b0;
                    core_w_load   <= 1'b0;
                    core_w_bank   <= 1'b0;
                end else begin
                    core_in_valid <= c1_in_valid;
                    core_w_load   <= c1_w_load;
                    core_w_bank   <= c1_w_bank;
                end
            end
            always_ff @(posedge clk) begin  // data only; qualified by the flags above
                core_in_a  <= act_rdata[ROWS*DATA_W-1:0];
                core_w_row <= wgt_rdata[COLS*DATA_W-1:0];
            end
        end else begin : g_direct
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_tag;
            assign unused_tag = c1_in_tag;
            /* verilator lint_on UNUSEDSIGNAL */
            assign core_in_valid = c1_in_valid;
            assign core_in_tag   = s_bank;
            assign core_w_load   = c1_w_load;
            assign core_w_bank   = c1_w_bank;
            assign core_in_a     = act_rdata[ROWS*DATA_W-1:0];
            assign core_w_row    = wgt_rdata[COLS*DATA_W-1:0];
        end
    endgenerate

    systolic_core #(.ROWS(ROWS), .COLS(COLS), .DATA_W(DATA_W), .ACC_W(ACC_W), .WBANKS(NB)) u_core (
        .clk(clk), .rst(rst),
        .in_valid(core_in_valid), .in_tag(core_in_tag), .in_a(core_in_a),
        .w_load(core_w_load), .w_bank(core_w_bank), .w_row(core_w_row),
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
            CSR_FEATURES:    csr_val = {30'd0, PIPE_IN != 0, DBUF != 0};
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
