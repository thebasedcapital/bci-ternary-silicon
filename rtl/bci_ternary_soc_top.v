// =============================================================================
// bci_ternary_soc_top.v
// Sky130HD Single-Port 1RW 64-bit OpenRAM + Hybrid Mask-ROM Macro Wrapper
// for `bci_ternary_core_v2`
//
// Memory Architecture (12.1x smaller than full 16x2KiB OpenRAM):
//   - Weight Storage: 29,952 B Mask-ROM (7,488 x 32b, 1-cycle sync, non-retaining)
//     + On-core 2x 264 B Ping-Pong DFF OTA Overlay (CRC-16-CCITT, atomic !busy swap)
//   - Working SRAM (3,548 B total, 1RW single-port OpenRAM compatible):
//       * ch_state: 176 x 114b (2,508 B) — 1RW sync
//       * x_q12:    44 x 64b  (352 B)   — 1RW 64-bit with 8-bit byte write mask (`x_wmask`)
//       * h_buf:    2 x 32 x 64b (512 B)— 2x 1RW 64-bit ping-pong banks (`h_bank_sel`, `h_wmask`)
//       * spk:      176 x 8b  (176 B)   — 1RW sync
// =============================================================================
`timescale 1ns/1ps

module bci_ternary_soc_top (
    input  wire        clk,
    input  wire        rst_n,

    // Bin execution control
    input  wire        start,
    input  wire        skip_norm,
    input  wire        zero_skip_en,
    input  wire        physics_fuse_en,
    output wire        busy,
    output wire        done,

    // Host spike-bin preload (176 channels x 8-bit, valid when !busy)
    input  wire        host_spk_we,
    input  wire [7:0]  host_spk_addr,
    input  wire [7:0]  host_spk_wdata,

    // Host channel-state init (176 channels x 114-bit, valid when !busy)
    input  wire        host_ch_we,
    input  wire [7:0]  host_ch_addr,
    input  wire [113:0] host_ch_wdata,

    // Atomic Ping-Pong 264 B OTA Shadow Bank Interface
    input  wire        ota_crc_clear,
    input  wire        ota_wr_en,
    input  wire [6:0]  ota_wr_addr,
    input  wire [31:0] ota_wr_data,
    input  wire        ota_commit_req,
    input  wire [15:0] ota_expected_crc,
    input  wire [15:0] ota_patch_seq,
    output wire        ota_overlay_en,
    output wire        ota_active_bank,
    output wire        ota_patch_ack,
    output wire        ota_patch_err,

    // External Mask-ROM & Bias-ROM interfaces (Foundry ROM compiler macros)
    output wire        rom_en,
    output wire [12:0] rom_addr,
    input  wire [31:0] rom_rdata,
    output wire [8:0]  bias_addr,
    input  wire signed [15:0] bias_rdata,

    // 7-DoF Q12 output stream
    output wire        out_valid,
    output wire [2:0]  out_idx,
    output wire signed [31:0] out_data
);

    // -------------------------------------------------------------------------
    // Core <-> Working SRAM wires
    // -------------------------------------------------------------------------
    wire [7:0]   spk_rd_addr;
    reg  [7:0]   spk_rd_data;

    wire [7:0]   ch_addr;
    wire         ch_we;
    wire signed [31:0] ch_mu_wr, ch_mad_wr, ch_mad_fast_wr;
    wire [15:0]  ch_zero_run_wr;
    reg  [113:0] ch_rdata;

    wire         x_we;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]   x_waddr;
    wire [6:0]   h_waddr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [5:0]   x_waddr4;
    wire [7:0]   x_wmask;
    wire signed [15:0] x_wdata;
    wire [5:0]   x_raddr4;
    reg  [63:0]  x_rdata4;

    wire         h_bank_sel;
    wire [4:0]   h_raddr4;
    reg  [63:0]  h_rdata4;
    wire         h_we;
    wire [4:0]   h_waddr4;
    wire [7:0]   h_wmask;
    wire signed [15:0] h_wdata;

    // -------------------------------------------------------------------------
    // 1RW Synchronous Working SRAM Behavioral Models (OpenRAM 1RW Drop-In)
    // -------------------------------------------------------------------------
    reg [7:0]   mem_spk [0:175];
    reg [113:0] mem_ch  [0:175];
    reg [63:0]  mem_x   [0:43];
    reg [63:0]  mem_h0  [0:31];
    reg [63:0]  mem_h1  [0:31];

    wire [63:0] x_wdata4 = {4{x_wdata}};
    wire [63:0] h_wdata4 = {4{h_wdata}};

    // Spike buffer (1RW, 176 x 8-bit)
    always @(posedge clk) begin
        if (host_spk_we && !busy)
            mem_spk[host_spk_addr] <= host_spk_wdata;
        else
            spk_rd_data <= mem_spk[spk_rd_addr];
    end

    // Channel normalizer state (1RW, 176 x 114-bit)
    // Layout: {alive0[113], was_active0[112], mu[111:80], mad[79:48], mad_fast[47:16], zero_run[15:0]}
    always @(posedge clk) begin
        if (host_ch_we && !busy) begin
            mem_ch[host_ch_addr] <= host_ch_wdata;
        end else if (ch_we) begin
            mem_ch[ch_addr][111:0] <= {ch_mu_wr, ch_mad_wr, ch_mad_fast_wr, ch_zero_run_wr};
        end else begin
            ch_rdata <= mem_ch[ch_addr];
        end
    end

    // Activation vector x_q12 (Single-Port 1RW, 44 x 64-bit, 8-bit byte write mask)
    integer bx;
    always @(posedge clk) begin
        if (x_we) begin
            for (bx = 0; bx < 8; bx = bx + 1) begin
                if (x_wmask[bx])
                    mem_x[x_waddr4][bx*8 +: 8] <= x_wdata4[bx*8 +: 8];
            end
        end else begin
            x_rdata4 <= mem_x[x_raddr4];
        end
    end

    // Hidden state h double-bank (2 x Single-Port 1RW, 32 x 64-bit, 8-bit byte write mask)
    integer bh;
    always @(posedge clk) begin
        if (!h_bank_sel) begin
            // Bank 0 is read bank; Bank 1 is write bank
            h_rdata4 <= mem_h0[h_raddr4];
            if (h_we) begin
                for (bh = 0; bh < 8; bh = bh + 1) begin
                    if (h_wmask[bh])
                        mem_h1[h_waddr4][bh*8 +: 8] <= h_wdata4[bh*8 +: 8];
                end
            end
        end else begin
            // Bank 1 is read bank; Bank 0 is write bank
            h_rdata4 <= mem_h1[h_raddr4];
            if (h_we) begin
                for (bh = 0; bh < 8; bh = bh + 1) begin
                    if (h_wmask[bh])
                        mem_h0[h_waddr4][bh*8 +: 8] <= h_wdata4[bh*8 +: 8];
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Instantiate Tapeout-Hardened Multiplier-Free Ternary Core v2
    // -------------------------------------------------------------------------
    bci_ternary_core_v2 u_core (
        .clk               (clk),
        .rst_n             (rst_n),
        .start             (start),
        .skip_norm         (skip_norm),
        .zero_skip_en      (zero_skip_en),
        .physics_fuse_en   (physics_fuse_en),
        .busy              (busy),
        .done              (done),

        .spk_rd_addr       (spk_rd_addr),
        .spk_rd_data       (spk_rd_data),

        .rom_en            (rom_en),
        .rom_addr          (rom_addr),
        .rom_rdata         (rom_rdata),

        .bias_addr         (bias_addr),
        .bias_rdata        (bias_rdata),

        .ch_addr           (ch_addr),
        .ch_alive0_rd      (ch_rdata[113]),
        .ch_was_active0_rd (ch_rdata[112]),
        .ch_mu_rd          (ch_rdata[111:80]),
        .ch_mad_rd         (ch_rdata[79:48]),
        .ch_mad_fast_rd    (ch_rdata[47:16]),
        .ch_zero_run_rd    (ch_rdata[15:0]),
        .ch_we             (ch_we),
        .ch_mu_wr          (ch_mu_wr),
        .ch_mad_wr         (ch_mad_wr),
        .ch_mad_fast_wr    (ch_mad_fast_wr),
        .ch_zero_run_wr    (ch_zero_run_wr),

        .x_we              (x_we),
        .x_waddr           (x_waddr),
        .x_waddr4          (x_waddr4),
        .x_wmask           (x_wmask),
        .x_wdata           (x_wdata),
        .x_raddr4          (x_raddr4),
        .x_rdata4          (x_rdata4),

        .h_bank_sel        (h_bank_sel),
        .h_raddr4          (h_raddr4),
        .h_rdata4          (h_rdata4),
        .h_we              (h_we),
        .h_waddr           (h_waddr),
        .h_waddr4          (h_waddr4),
        .h_wmask           (h_wmask),
        .h_wdata           (h_wdata),

        .ota_crc_clear     (ota_crc_clear),
        .ota_wr_en         (ota_wr_en),
        .ota_wr_addr       (ota_wr_addr),
        .ota_wr_data       (ota_wr_data),
        .ota_commit_req    (ota_commit_req),
        .ota_expected_crc  (ota_expected_crc),
        .ota_patch_seq     (ota_patch_seq),
        .ota_overlay_en    (ota_overlay_en),
        .ota_active_bank   (ota_active_bank),
        .ota_patch_ack     (ota_patch_ack),
        .ota_patch_err     (ota_patch_err),

        .out_valid         (out_valid),
        .out_idx           (out_idx),
        .out_data          (out_data)
    );

endmodule
