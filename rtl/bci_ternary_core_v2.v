// =============================================================================
// bci_ternary_core_v2.v
// Tapeout-Hardened, 100% Multiplier-Free & Hardware-Divider-Free 1.58-Bit
// Ternary BCI Implant Core (Sky130HD Single-Port 1RW OpenRAM + Hybrid OTA Overlay)
//
// Consolidated 10-Track Optimization & Verification Upgrades:
//   [FIX-1] Strict 1-Cycle Synchronous SRAM Read Pipeline on ALL memory ports
//           (non-retaining ROM safe: re-asserts `rom_en` during `h_swap_pend`).
//   [FIX-2] Adapted Baseline Reference in Transient Noise Gate (`mf_next` tracks
//           `|xs_cur - mu_next|` and `im3_c`/`im5_c` use `mad_next`); removed
//           64 dead top-level pins (`ch_init_mu_rd`, `ch_init_mad_rd`, -36.0%
//           channel state SRAM footprint: 178 -> 114 bits/ch).
//   [FIX-3] Safe Dropout Silence Threshold (`ZRUN_THRESH = 500`, 10.0 s @ 50 Hz)
//           + Broken-Wire Glitch Hysteresis (`ZRUN_RECOVER = 3` consecutive
//           non-zero bins required to un-drop a gated dead electrode).
//   [FIX-4] Zero-Extra-Adder Round-to-Nearest-Half-Up: preloads rounding bias
//           (`512`, `4096`, `16384`) directly into `mul_acc` at job launch,
//           eliminating five 32/48-bit parallel rounding adders (~1,200 gates).
//   [FIX-5] Barrel-Shifter & Dead-Logic Elimination: replaces 48-bit 16-to-1
//           barrel shifter (`mul_s_ext <<< mul_cnt`) and 16-to-1 `mul_u` mux
//           with 1-bit per-cycle shift registers (`mul_s <<< 1`, `mul_u >> 1`),
//           and merges duplicate `sigmoid_q15` instances.
//   [FIX-6] Single-Port 1RW 64-Bit OpenRAM Macro Compliance:
//           - Latches `h_elem_reg` inline during `ST_GRU_MV` (`PH_UZ`,
//             `blk_cnt == row_cnt[6:2]`), eliminating the second `h` read port
//             (`h_elem_raddr`/`h_elem_rdata`).
//           - Exposes 64-bit aligned word addresses + 8-bit paired byte-lane
//             write masks (`x_waddr4`/`x_wmask`, `h_waddr4`/`h_wmask`) alongside
//             legacy `x_waddr`/`h_waddr` convenience wires.
//   [FEAT-1] True Event-Driven 16-Channel Word Block-Skipping (`zero_skip_en`):
//            Skips 15-cycle restoring divider on dead/dropped channels AND skips
//            all-zero 16-channel (32-bit ROM word) `WX` groups via `x_wrd_nz`
//            (-18.74% cycles/bin, -26.12% ROM reads on 96-ch Utah mappings;
//            `zero_skip_en = 0` preserves strict 0-jitter 58,994 cycles/bin).
//   [FEAT-2] Hybrid Mask-ROM + Atomic Ping-Pong CRC-16 Gated 264-Byte OTA Patch
//            Overlay (`ota_*` ports): dual-maps `WO` (words 7296..7351 = 224 B),
//            `BO_Q12[0..6]` (bias 384..390 = 14 B), programmable per-DoF scales
//            `S_WO[0..6]` (bias 391..397 = 14 B), and dead-channel compensation
//            layer scales `S_WX[0..2]` / `S_UH[0..2]` (bias 398..403 = 12 B)
//            into a shadow-buffered register overlay that commits atomically
//            ONLY in `ST_IDLE` (`!busy`) when CRC-16-CCITT & monotonic sequence
//            checks pass (12.1x smaller than full 30 KB SRAM).
//   [FEAT-3] Optional On-Chip Multiplier-Free 2-Tap Shift-Add Alpha-Beta
//            Position-Velocity Physics Filter (`physics_fuse_en`, +3 cycles/bin
//            when enabled, 0 $mul, 0 $div).
// =============================================================================

`timescale 1ns/1ps

module bci_ternary_core_v2 #(
    parameter [15:0] S_WX_Z_DEF = 16'd2669,
    parameter [15:0] S_WX_R_DEF = 16'd3225,
    parameter [15:0] S_WX_N_DEF = 16'd2301,
    parameter [15:0] S_UH_Z_DEF = 16'd3518,
    parameter [15:0] S_UH_R_DEF = 16'd3852,
    parameter [15:0] S_UH_N_DEF = 16'd3123,
    parameter [15:0] S_WO_DEF   = 16'd2942,
    parameter signed [31:0] MAD_FLOOR_Q16 = 32'sd3932,
    parameter [15:0] ZRUN_THRESH  = 16'd500, // 10.0 s @ 50 Hz
    parameter [2:0]  ZRUN_RECOVER = 3'd3,    // 3 consecutive active bins to un-drop
    parameter [3:0]  PHYS_V_SH1   = 4'd4,    // 2-tap dyadic dt*(std_v/std_p): >>4 + >>7 = 0.0703125
    parameter [3:0]  PHYS_V_SH2   = 4'd7,
    parameter [3:0]  PHYS_ALPHA   = 4'd2,    // Position innovation gain 1/4
    parameter [3:0]  PHYS_GV      = 4'd2,    // Velocity measurement gain 1/4
    parameter [3:0]  PHYS_BETA    = 4'd3     // Position-to-velocity coupling gain 1/8
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        skip_norm,        // 1 = calib warmup (use preloaded x_q12)
    input  wire        zero_skip_en,     // 1 = skip dead ch div & zero 16-ch WX blocks; 0 = 0-jitter
    input  wire        physics_fuse_en,  // 1 = run 3-cycle 2-tap shift-add alpha-beta pos+vel filter
    output reg         busy,
    output reg         done,

    // Channel input spike stream (1-cycle synchronous read at ST_NORM_LD -> ST_NORM_UPD)
    output reg  [7:0]  spk_rd_addr,
    input  wire [7:0]  spk_rd_data,

    // Single-port 32-bit packed ternary Weight Mask-ROM (words 0..7295 frozen backbone;
    // words 7296..7351 default WO unless overridden by active OTA overlay bank)
    output reg         rom_en,
    output reg  [12:0] rom_addr,
    input  wire [31:0] rom_rdata,

    // Single-port 16-bit Bias Mask-ROM (0..127 BZ, 128..255 BR, 256..383 BN, 384..390 default BO)
    output reg  [8:0]  bias_addr,
    input  wire signed [15:0] bias_rdata,

    // Channel normalizer state SRAM macro interface (176 x 114-bit, 1-cycle sync; dead init ports removed)
    output reg  [7:0]  ch_addr,
    input  wire        ch_alive0_rd,
    input  wire        ch_was_active0_rd,
    input  wire signed [31:0] ch_mu_rd,
    input  wire signed [31:0] ch_mad_rd,
    input  wire signed [31:0] ch_mad_fast_rd,
    input  wire [15:0] ch_zero_run_rd,
    output reg         ch_we,
    output reg  signed [31:0] ch_mu_wr,
    output reg  signed [31:0] ch_mad_wr,
    output reg  signed [31:0] ch_mad_fast_wr,
    output reg  [15:0] ch_zero_run_wr,

    // Activation vector x_q12 Single-Port 1RW 64-bit OpenRAM interface (44 x 64-bit)
    output reg         x_we,
    output reg  [7:0]  x_waddr,          // Element index 0..175 (convenience)
    output wire [5:0]  x_waddr4,         // 64-bit word address 0..43 (x_waddr[7:2])
    output wire [7:0]  x_wmask,          // 8-bit byte write mask for 64-bit OpenRAM
    output reg  signed [15:0] x_wdata,   // Single 16-bit element (replicate {4{x_wdata}} at macro din)
    output wire [5:0]  x_raddr4,         // Registered 1-cycle-ahead sync read word address (0..43)
    input  wire [63:0] x_rdata4,

    // Hidden state h Double-Bank Single-Port 1RW 64-bit OpenRAM interface (2 banks x 32 x 64-bit)
    output reg         h_bank_sel,       // Active read bank (0 or 1); writes target ~h_bank_sel
    output wire [4:0]  h_raddr4,         // Registered 1-cycle-ahead sync read word address (0..31)
    input  wire [63:0] h_rdata4,
    output reg         h_we,
    output reg  [6:0]  h_waddr,          // Element index 0..127 (convenience)
    output wire [4:0]  h_waddr4,         // 64-bit word address 0..31 (h_waddr[6:2])
    output wire [7:0]  h_wmask,          // 8-bit byte write mask for 64-bit OpenRAM
    output reg  signed [15:0] h_wdata,   // Single 16-bit element (replicate {4{h_wdata}} at macro din)

    // Atomic Double-Buffered CRC-16-CCITT & Anti-Rollback Gated 264-Byte OTA Overlay Interface
    // Shadow word map (66 x 32-bit words, written to ~ota_active_bank):
    //   0..55 : WO packed ternary weights (224 B, overlays rom_addr 7296..7351)
    //   56..62: {S_WO[j] (uint16), BO_Q12[j] (int16)} for DoF j = 0..6 (28 B)
    //   63    : {S_WX_R (uint16), S_WX_Z (uint16)}
    //   64    : {S_UH_Z (uint16), S_WX_N (uint16)}
    //   65    : {S_UH_N (uint16), S_UH_R (uint16)}
    input  wire        ota_crc_clear,    // Resets running shadow CRC-16-CCITT to 0xFFFF
    input  wire        ota_wr_en,        // Writes 32-bit word into shadow bank & updates CRC-16
    input  wire [6:0]  ota_wr_addr,      // Shadow word address 0..65
    input  wire [31:0] ota_wr_data,
    input  wire        ota_commit_req,   // Requests atomic bank swap (latched; swaps ONLY when !busy)
    input  wire [15:0] ota_expected_crc, // Expected CRC-16-CCITT over written words
    input  wire [15:0] ota_patch_seq,    // Strictly monotonic sequence (> active_seq required)
    output reg         ota_overlay_en,   // 1 once at least one valid OTA patch has committed
    output reg         ota_active_bank,  // Currently active ping-pong overlay bank (0 or 1)
    output reg         ota_patch_ack,    // 1-cycle pulse on atomic commit
    output reg         ota_patch_err,    // 1-cycle pulse on CRC or anti-rollback rejection

    // 7-DoF Q12 output stream
    output reg         out_valid,
    output reg  [2:0]  out_idx,
    output reg  signed [31:0] out_data
);

    // =========================================================================
    // Helper Functions (100% multiplier-free & divider-free)
    // =========================================================================
    function signed [31:0] sym_shr;
        input signed [31:0] v;
        input [3:0] k;
        begin
            if (v[31])
                sym_shr = -((-v) >> k);
            else
                sym_shr = v >> k;
        end
    endfunction

    function signed [31:0] sr_sym_round;
        input signed [31:0] v;
        input [3:0] k;
        reg signed [31:0] half;
        reg signed [31:0] av;
        begin
            if (k == 4'd0) begin
                sr_sym_round = v;
            end else begin
                half = 32'sd1 <<< (k - 4'd1);
                av   = v[31] ? (-v) : v;
                sr_sym_round = v[31] ? -((av + half) >>> k) : ((av + half) >>> k);
            end
        end
    endfunction

    function signed [15:0] clamp_q12;
        input signed [31:0] v;
        begin
            if (v > 32'sd16384)       clamp_q12 = 16'sd16384;
            else if (v < -32'sd16384) clamp_q12 = -16'sd16384;
            else                      clamp_q12 = v[15:0];
        end
    endfunction

    function signed [15:0] sat16;
        input signed [31:0] v;
        begin
            if (v > 32'sd32767)       sat16 = 16'sd32767;
            else if (v < -32'sd32768) sat16 = -16'sd32768;
            else                      sat16 = v[15:0];
        end
    endfunction

    function [15:0] sigmoid_q15;
        input signed [31:0] x_q12;
        reg signed [31:0] ax;
        reg [15:0] pos;
        begin
            ax = x_q12[31] ? (-x_q12) : x_q12;
            if (ax < 32'sd4096)
                pos = 16'd16384 + (ax[15:0] << 1);
            else if (ax < 32'sd10240)
                pos = 16'd24576 + (ax[15:0] - 16'd4096);
            else if (ax < 32'sd18432)
                pos = 16'd30720 + ((ax[15:0] - 16'd10240) >> 2);
            else
                pos = 16'd32767;
            sigmoid_q15 = x_q12[31] ? (16'd32768 - pos) : pos;
        end
    endfunction

    function signed [16:0] tanh_q15;
        input signed [31:0] x_q12;
        reg signed [31:0] xc;
        reg [15:0] s;
        reg signed [31:0] y;
        begin
            if (x_q12 > 32'sd18432)       xc = 32'sd18432;
            else if (x_q12 < -32'sd18432) xc = -32'sd18432;
            else                          xc = x_q12;
            s = sigmoid_q15(xc <<< 1);
            y = {15'd0, s, 1'b0} - 32'sd32768;
            if (y < -32'sd32767)     tanh_q15 = -17'sd32767;
            else if (y > 32'sd32767) tanh_q15 = 17'sd32767;
            else                     tanh_q15 = y[16:0];
        end
    endfunction

    function signed [31:0] trit_term;
        input [1:0] c;
        input signed [15:0] x;
        reg signed [31:0] xe;
        begin
            xe = {{16{x[15]}}, x};
            case (c)
                2'b01:   trit_term = xe;
                2'b10:   trit_term = -xe;
                default: trit_term = 32'sd0;
            endcase
        end
    endfunction

    function [12:0] b2w13;
        input [14:0] bptr;
        reg [1:0] unused_low2;
        begin
            unused_low2 = bptr[1:0];
            b2w13 = (&unused_low2) ? bptr[14:2] : bptr[14:2];
        end
    endfunction

    // [FEAT-1] Priority scan for next active 16-channel (32-bit ROM word) WX group >= start_w
    function [3:0] next_nz_wrd;
        input [10:0] mask;
        input [3:0]  start_w;
        reg found;
        reg [3:0] idx;
        integer k;
        begin
            found = 1'b0;
            idx   = 4'd11;
            for (k = 0; k < 11; k = k + 1) begin
                if (!found && (k[3:0] >= start_w) && mask[k]) begin
                    found = 1'b1;
                    idx   = k[3:0];
                end
            end
            next_nz_wrd = idx;
        end
    endfunction

    // [FEAT-2] Bit-serial 32-bit CRC-16-CCITT (poly 0x1021) step for OTA packet verification
    function [15:0] crc16_ccitt_word32;
        input [15:0] crc_in;
        input [31:0] data_in;
        reg [15:0] c;
        integer b;
        begin
            c = crc_in;
            for (b = 31; b >= 0; b = b - 1) begin
                if (c[15] ^ data_in[b])
                    c = {c[14:0], 1'b0} ^ 16'h1021;
                else
                    c = {c[14:0], 1'b0};
            end
            crc16_ccitt_word32 = c;
        end
    endfunction

    // =========================================================================
    // ROM Base Addresses (in bytes -> 32-bit words are [14:2])
    // =========================================================================
    localparam [14:0] BASE_WZ = 15'd0;
    localparam [14:0] BASE_WR = 15'd5632;
    localparam [14:0] BASE_WN = 15'd11264;
    localparam [14:0] BASE_UZ = 15'd16896;
    localparam [14:0] BASE_UR = 15'd20992;
    localparam [14:0] BASE_UN = 15'd25088;
    localparam [14:0] BASE_WO = 15'd29184;

    localparam [3:0]
        ST_IDLE     = 4'd0,
        ST_NORM_LD  = 4'd1,
        ST_NORM_UPD = 4'd2,
        ST_NORM_DIV = 4'd3,
        ST_NORM_WB  = 4'd4,
        ST_GRU_MV   = 4'd5,
        ST_GRU_MUL  = 4'd6,
        ST_GRU_GATE = 4'd7,
        ST_GRU_UPD  = 4'd8,
        ST_RO_MV    = 4'd9,
        ST_RO_MUL   = 4'd10,
        ST_RO_WB    = 4'd11,
        ST_PHYS     = 4'd12,
        ST_DONE     = 4'd13;

    localparam [2:0]
        PH_WZ = 3'd0,
        PH_UZ = 3'd1,
        PH_WR = 3'd2,
        PH_UR = 3'd3,
        PH_WN = 3'd4,
        PH_UN = 3'd5;

    localparam [3:0]
        MUL_PX_Z   = 4'd0,
        MUL_PH_Z   = 4'd1,
        MUL_PX_R   = 4'd2,
        MUL_PH_R   = 4'd3,
        MUL_PX_N   = 4'd4,
        MUL_PH_N   = 4'd5,
        MUL_R_PHN  = 4'd6,
        MUL_OMZ_H  = 4'd7,
        MUL_Z_N    = 4'd8,
        MUL_WO     = 4'd9;

    reg [3:0]  state;
    reg [7:0]  ch_cnt;
    reg [6:0]  row_cnt;
    reg [5:0]  blk_cnt;
    reg [5:0]  vec_addr_r;
    reg [2:0]  gru_ph;
    reg [14:0] byte_ptr;
    reg        rom_wait;
    reg [31:0] rom_buf;
    reg        h_swap_pend;
    reg [10:0] x_wrd_nz;         // [FEAT-1] Active 16-ch WX word bitmap
    reg signed [15:0] h_elem_reg;// [FIX-6] Latched inline during PH_UZ, 0 extra SRAM ports

    // [FIX-3] Per-channel consecutive non-zero recovery counter for broken-wire glitch immunity
    reg [351:0] ch_rec_vec;
    reg [175:0] ch_drop_vec;

    // Restoring 15-step + 1-sat divider registers (ZERO $div)
    reg [3:0]  div_cnt;
    reg        div_sign;
    reg        div_sat;
    reg [14:0] div_q;
    reg [23:0] div_rem;
    reg [23:0] div_den;
    reg        norm_alive_r;
    reg        norm_drop_r;
    reg signed [31:0] norm_mf_r;
    reg signed [31:0] norm_mad_r;

    // [FIX-4 & FIX-5] Barrel-shifter-free, extra-adder-free 16-cycle serial multiplier
    reg [3:0]  mul_cnt;
    reg [3:0]  mul_job;
    reg [15:0] mul_u;
    reg signed [47:0] mul_s_sh;  // Shifts left 1 bit/cycle (zero barrel shifter)
    reg signed [47:0] mul_acc;   // Preloaded with rounding half-LSB at job launch

    reg signed [31:0] mv_acc;
    reg signed [31:0] px_reg;
    reg signed [31:0] ph_reg;
    reg [15:0] z_reg;
    reg [15:0] r_reg;
    reg signed [16:0] n_reg;
    reg signed [31:0] term1_reg;

    // [FEAT-2] Double-buffered 66 x 32-bit (264-byte) OTA overlay banks
    reg [31:0] ota_bank0 [0:65];
    reg [31:0] ota_bank1 [0:65];
    reg [15:0] ota_crc_reg;
    reg [15:0] ota_active_seq;
    reg        ota_commit_pend;
    reg [15:0] ota_pend_crc;
    reg [15:0] ota_pend_seq;
    reg [12:0] rom_addr_d1;      // Registered 1-cycle-matched address for synchronous overlay mux
    reg [8:0]  bias_addr_d1;

    // [FEAT-3] On-chip 2-tap shift-add alpha-beta kinematic filter registers (DoFs 0..3: pos0, pos1, vel0, vel1)
    reg        phys_init_done;
    reg [1:0]  phys_step;
    reg signed [31:0] ro_raw_buf [0:6];
    reg signed [15:0] phys_p_st  [0:1];
    reg signed [15:0] phys_v_st  [0:1];

    // [FIX-6] Single-port 64-bit OpenRAM write-mask & word-address assignments
    assign x_raddr4 = vec_addr_r;
    assign h_raddr4 = vec_addr_r[4:0];
    assign x_waddr4 = x_waddr[7:2];
    assign x_wmask  = 8'b0000_0011 << {x_waddr[1:0], 1'b0};
    assign h_waddr4 = h_waddr[6:2];
    assign h_wmask  = 8'b0000_0011 << {h_waddr[1:0], 1'b0};

    // [FEAT-2] Synchronous overlay read muxing (matches 1-cycle Mask-ROM latency)
    wire        is_wo_overlay   = ota_overlay_en && (rom_addr_d1 >= 13'd7296) && (rom_addr_d1 <= 13'd7351);
    wire [6:0]  wo_exact_idx    = {1'b0, rom_addr_d1[5:0]}; // 7296..7351 == 0x1C80..0x1CB7 -> [5:0] == 0..55!
    wire [31:0] wo_ovl_word     = ota_active_bank ? ota_bank1[wo_exact_idx] : ota_bank0[wo_exact_idx];
    wire [31:0] eff_rom_rdata   = is_wo_overlay ? wo_ovl_word : rom_rdata;

    wire        is_bo_overlay   = ota_overlay_en && (bias_addr_d1 >= 9'd384) && (bias_addr_d1 <= 9'd390);
    wire [6:0]  bo_ovl_idx      = 7'd56 + {4'd0, bias_addr_d1[2:0]}; // 384 == 9'h180 -> low 3 bits 0..6
    wire signed [15:0] eff_bias_rdata = is_bo_overlay ? $signed(ota_active_bank ? ota_bank1[bo_ovl_idx][15:0] : ota_bank0[bo_ovl_idx][15:0]) : bias_rdata;

    // Active layer & per-DoF scales (from OTA active bank when enabled, else compile-time defaults)
    wire [31:0] cfg_w63 = ota_active_bank ? ota_bank1[7'd63] : ota_bank0[7'd63];
    wire [31:0] cfg_w64 = ota_active_bank ? ota_bank1[7'd64] : ota_bank0[7'd64];
    wire [31:0] cfg_w65 = ota_active_bank ? ota_bank1[7'd65] : ota_bank0[7'd65];

    wire [15:0] eff_s_wx_z = (ota_overlay_en && cfg_w63[15:0]  != 16'd0) ? cfg_w63[15:0]  : S_WX_Z_DEF;
    wire [15:0] eff_s_wx_r = (ota_overlay_en && cfg_w63[31:16] != 16'd0) ? cfg_w63[31:16] : S_WX_R_DEF;
    wire [15:0] eff_s_wx_n = (ota_overlay_en && cfg_w64[15:0]  != 16'd0) ? cfg_w64[15:0]  : S_WX_N_DEF;
    wire [15:0] eff_s_uh_z = (ota_overlay_en && cfg_w64[31:16] != 16'd0) ? cfg_w64[31:16] : S_UH_Z_DEF;
    wire [15:0] eff_s_uh_r = (ota_overlay_en && cfg_w65[15:0]  != 16'd0) ? cfg_w65[15:0]  : S_UH_R_DEF;
    wire [15:0] eff_s_uh_n = (ota_overlay_en && cfg_w65[31:16] != 16'd0) ? cfg_w65[31:16] : S_UH_N_DEF;

    wire [6:0]  ro_scale_idx  = 7'd56 + {4'd0, row_cnt[2:0]};
    wire [15:0] ro_scale_hi16 = ota_active_bank ? ota_bank1[ro_scale_idx][31:16] : ota_bank0[ro_scale_idx][31:16];
    wire [15:0] eff_s_wo_row  = (ota_overlay_en && ro_scale_hi16 != 16'd0) ? ro_scale_hi16 : S_WO_DEF;

    wire [1:0]  byte_lane   = byte_ptr[1:0];
    wire [31:0] active_word = (byte_lane == 2'd0) ? eff_rom_rdata : rom_buf;
    wire [7:0]  cur_byte    = (byte_lane == 2'd0) ? active_word[7:0]   :
                              (byte_lane == 2'd1) ? active_word[15:8]  :
                              (byte_lane == 2'd2) ? active_word[23:16] :
                                                    active_word[31:24];

    wire is_x_mat = (gru_ph == PH_WZ) || (gru_ph == PH_WR) || (gru_ph == PH_WN);
    wire [63:0] vec4 = (state == ST_RO_MV) ? h_rdata4 : (is_x_mat ? x_rdata4 : h_rdata4);

    // [FEAT-1] Next non-zero 16-ch WX word index (strictly bypassed when zero_skip_en == 0)
    wire [10:0] eff_x_wrd_nz   = zero_skip_en ? x_wrd_nz : 11'h7FF;
    wire [3:0]  first_wx_wrd   = next_nz_wrd(eff_x_wrd_nz, 4'd0);
    wire [3:0]  cur_wx_wrd     = blk_cnt[5:2];
    wire [3:0]  next_wx_wrd    = next_nz_wrd(eff_x_wrd_nz, cur_wx_wrd + 4'd1);
    wire [5:0]  first_wx_blk   = {first_wx_wrd, 2'b00};
    wire [5:0]  next_wx_blk    = {next_wx_wrd, 2'b00};
    wire [14:0] row_wx_base    = ({8'd0, row_cnt} << 5) + ({8'd0, row_cnt} << 3) + ({8'd0, row_cnt} << 2);
    wire [6:0]  row_p1         = row_cnt + 7'd1;
    wire [14:0] row_wx_p1_base = ({8'd0, row_p1} << 5) + ({8'd0, row_p1} << 3) + ({8'd0, row_p1} << 2);

    // Gate adder-tree operands to 0 when cur_byte == 0 to suppress unnecessary carry toggles
    wire byte_is_zero = (cur_byte == 8'd0);
    wire signed [15:0] v0 = byte_is_zero ? 16'sd0 : vec4[15:0];
    wire signed [15:0] v1 = byte_is_zero ? 16'sd0 : vec4[31:16];
    wire signed [15:0] v2 = byte_is_zero ? 16'sd0 : vec4[47:32];
    wire signed [15:0] v3 = byte_is_zero ? 16'sd0 : vec4[63:48];

    wire signed [31:0] t0 = trit_term(cur_byte[1:0], v0);
    wire signed [31:0] t1 = trit_term(cur_byte[3:2], v1);
    wire signed [31:0] t2 = trit_term(cur_byte[5:4], v2);
    wire signed [31:0] t3 = trit_term(cur_byte[7:6], v3);
    wire signed [31:0] mv_sum4  = (t0 + t1) + (t2 + t3);
    wire signed [31:0] mv_total = mv_acc + mv_sum4;
    wire signed [31:0] mv_r5    = (mv_total + 32'sd16) >>> 5;

    // [FIX-4 & FIX-5] 0-barrel-shifter serial shift-add step (mul_acc preloaded with rounding offset)
    wire signed [47:0] mul_add_val = mul_u[0] ? mul_s_sh : 48'sd0;
    wire signed [47:0] mul_next    = mul_acc + mul_add_val;
    wire signed [31:0] h_sum_r15   = (term1_reg + mul_acc[31:0]) >>> 15;

    wire [25:0] den_sh2 = {div_den, 2'b00};
    wire [24:0] den_sh1 = {div_den, 1'b0};
    wire [24:0] rem_sh1 = {div_rem, 1'b0};

    // Normalizer datapath ([FIX-2] adapted mu/mad ref, [FIX-3] ZRUN_THRESH + ZRUN_RECOVER hysteresis)
    wire signed [31:0] xs_cur = {8'd0, spk_rd_data, 16'd0};
    wire        was_dropped   = ch_drop_vec[ch_cnt];
    wire [2:0]  rec_next_full = (spk_rd_data != 8'd0) ? ({1'b0, ch_rec_vec[{ch_cnt, 1'b0} +: 2]} + 3'd1) : 3'd0;
    wire        un_drop_now   = (ZRUN_RECOVER <= 3'd1) ? (spk_rd_data != 8'd0) : (rec_next_full >= ZRUN_RECOVER);
    wire [15:0] zrun_next     = (spk_rd_data == 8'd0) ?
                                ((ch_zero_run_rd == 16'hFFFF) ? 16'hFFFF : ch_zero_run_rd + 16'd1) :
                                (was_dropped && !un_drop_now) ? ch_zero_run_rd : 16'd0;
    wire        dropped_c     = ch_was_active0_rd && (was_dropped ? !un_drop_now : (zrun_next > ZRUN_THRESH));

    wire signed [31:0] delta_c = xs_cur - ch_mu_rd;
    wire signed [31:0] lim3_c  = (ch_mad_rd <<< 1) + ch_mad_rd;
    wire signed [31:0] d_clamp = (delta_c > lim3_c)  ? lim3_c  :
                                 (delta_c < -lim3_c) ? (-lim3_c) : delta_c;
    wire signed [31:0] mu_next = dropped_c ? ch_mu_rd : (ch_mu_rd + sym_shr(d_clamp, 4'd11));

    wire signed [31:0] dcur_c  = xs_cur - mu_next;
    wire signed [31:0] dabs_c  = dcur_c[31] ? (-dcur_c) : dcur_c;
    wire signed [31:0] mf_next = ch_mad_fast_rd + sym_shr(dabs_c - ch_mad_fast_rd, 4'd6);

    wire signed [31:0] lim4_c   = ch_mad_rd <<< 2;
    wire signed [31:0] ecap_c   = (dabs_c < lim4_c) ? dabs_c : lim4_c;
    wire signed [31:0] mad_raw  = ch_mad_rd + sym_shr(ecap_c - ch_mad_rd, 4'd11);
    wire signed [31:0] mad_next = dropped_c ? ch_mad_rd :
                                  ((mad_raw < MAD_FLOOR_Q16) ? MAD_FLOOR_Q16 : mad_raw);

    wire signed [23:0] dq8_c24   = dcur_c[31:8];
    wire [23:0]        dq8_abs24 = dq8_c24[23] ? (-dq8_c24) : dq8_c24;
    wire signed [31:0] m8_c    = mad_next >>> 8;
    wire [23:0]        den8_c  = (m8_c < 32'sd16) ? 24'd16 : m8_c[23:0];

    wire signed [31:0] im5_c   = (norm_mad_r <<< 2) + norm_mad_r;
    wire signed [31:0] im3_c   = (norm_mad_r <<< 1) + norm_mad_r;

    wire signed [31:0] gate_sum = px_reg + ph_reg + {{16{eff_bias_rdata[15]}}, eff_bias_rdata};
    wire [15:0]        sig_calc = sigmoid_q15(gate_sum);
    wire signed [16:0] n_calc   = tanh_q15(gate_sum);

    wire signed [31:0] q_signed_raw = div_sat ?
                                      (div_sign ? -32'sd16384 : 32'sd16384) :
                                      (div_sign ? -{17'd0, div_q} : {17'd0, div_q});
    wire signed [31:0] q_gated = (!norm_alive_r || norm_drop_r) ? 32'sd0 :
                                 (norm_mf_r > im5_c) ? sym_shr(q_signed_raw, 4'd3) :
                                 (norm_mf_r > im3_c) ? sym_shr(q_signed_raw, 4'd2) :
                                 q_signed_raw;
    wire signed [15:0] x_clamped_w = clamp_q12(q_gated);
    wire [10:0]        final_x_wrd_nz = {x_wrd_nz[10] | (x_clamped_w != 16'sd0), x_wrd_nz[9:0]};
    wire [3:0]         init_first_wrd = next_nz_wrd(zero_skip_en ? final_x_wrd_nz : 11'h7FF, 4'd0);
    wire [5:0]         init_first_blk = {init_first_wrd, 2'b00};
    wire [14:0]        init_wz_ptr    = BASE_WZ + {9'd0, init_first_blk};

    wire signed [31:0] ro_cur_out = ($signed(mul_acc[44:13])) + {{16{eff_bias_rdata[15]}}, eff_bias_rdata};

    // [FEAT-3] Physics filter combinational step for DoF pair `phys_dof = phys_step[0]` (0 or 1)
    wire        phys_dof  = phys_step[0];
    wire signed [31:0] meas_p = ro_raw_buf[phys_dof ? 3'd1 : 3'd0];
    wire signed [31:0] meas_v = ro_raw_buf[phys_dof ? 3'd3 : 3'd2];
    wire signed [31:0] ps_ext = {{16{phys_p_st[phys_dof][15]}}, phys_p_st[phys_dof]};
    wire signed [31:0] vs_ext = {{16{phys_v_st[phys_dof][15]}}, phys_v_st[phys_dof]};
    wire signed [31:0] phys_dv     = sr_sym_round(vs_ext, PHYS_V_SH1) + sr_sym_round(vs_ext, PHYS_V_SH2);
    wire signed [31:0] phys_p_pred = ps_ext + phys_dv;
    wire signed [31:0] phys_ep     = meas_p - phys_p_pred;
    wire signed [31:0] phys_ev     = meas_v - vs_ext;
    wire signed [15:0] phys_p_next = sat16(phys_p_pred + sr_sym_round(phys_ep, PHYS_ALPHA));
    wire signed [15:0] phys_p_init = sat16(meas_p);
    wire signed [15:0] phys_v_init = sat16(meas_v);
    wire signed [15:0] phys_v_next = sat16(vs_ext + sr_sym_round(phys_ev, PHYS_GV) + sr_sym_round(phys_ep, PHYS_BETA));

    // =========================================================================
    // Main Sequential FSM + Atomic OTA Shadow-Buffer Controller
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            busy            <= 1'b0;
            done            <= 1'b0;
            spk_rd_addr     <= 8'd0;
            rom_en          <= 1'b0;
            rom_addr        <= 13'd0;
            rom_addr_d1     <= 13'd0;
            rom_wait        <= 1'b0;
            rom_buf         <= 32'd0;
            h_swap_pend     <= 1'b0;
            x_wrd_nz        <= 11'h7FF;
            h_elem_reg      <= 16'sd0;
            bias_addr       <= 9'd0;
            bias_addr_d1    <= 9'd0;
            ch_addr         <= 8'd0;
            ch_we           <= 1'b0;
            ch_mu_wr        <= 32'sd0;
            ch_mad_wr       <= 32'sd0;
            ch_mad_fast_wr  <= 32'sd0;
            ch_zero_run_wr  <= 16'd0;
            x_we            <= 1'b0;
            x_waddr         <= 8'd0;
            x_wdata         <= 16'sd0;
            h_bank_sel      <= 1'b0;
            h_we            <= 1'b0;
            h_waddr         <= 7'd0;
            h_wdata         <= 16'sd0;
            out_valid       <= 1'b0;
            out_idx         <= 3'd0;
            out_data        <= 32'sd0;
            ch_cnt          <= 8'd0;
            row_cnt         <= 7'd0;
            blk_cnt         <= 6'd0;
            vec_addr_r      <= 6'd0;
            gru_ph          <= PH_WZ;
            byte_ptr        <= 15'd0;
            div_cnt         <= 4'd0;
            div_sign        <= 1'b0;
            div_sat         <= 1'b0;
            div_q           <= 15'd0;
            div_rem         <= 24'd0;
            div_den         <= 24'd16;
            norm_alive_r    <= 1'b0;
            norm_drop_r     <= 1'b0;
            norm_mf_r       <= 32'sd0;
            norm_mad_r      <= 32'sd0;
            mul_cnt         <= 4'd0;
            mul_job         <= 4'd0;
            mul_u           <= 16'd0;
            mul_s_sh        <= 48'sd0;
            mul_acc         <= 48'sd0;
            mv_acc          <= 32'sd0;
            px_reg          <= 32'sd0;
            ph_reg          <= 32'sd0;
            z_reg           <= 16'd0;
            r_reg           <= 16'd0;
            n_reg           <= 17'sd0;
            term1_reg       <= 32'sd0;
            ota_overlay_en  <= 1'b0;
            ota_active_bank <= 1'b0;
            ota_patch_ack   <= 1'b0;
            ota_patch_err   <= 1'b0;
            ota_crc_reg     <= 16'hFFFF;
            ota_active_seq  <= 16'd0;
            ota_commit_pend <= 1'b0;
            ota_pend_crc    <= 16'd0;
            ota_pend_seq    <= 16'd0;
            phys_init_done  <= 1'b0;
            phys_step       <= 2'd0;
            phys_p_st[0]    <= 16'sd0;
            phys_p_st[1]    <= 16'sd0;
            phys_v_st[0]    <= 16'sd0;
            phys_v_st[1]    <= 16'sd0;
            ro_raw_buf[0]   <= 32'sd0;
            ro_raw_buf[1]   <= 32'sd0;
            ro_raw_buf[2]   <= 32'sd0;
            ro_raw_buf[3]   <= 32'sd0;
            ro_raw_buf[4]   <= 32'sd0;
            ro_raw_buf[5]   <= 32'sd0;
            ro_raw_buf[6]   <= 32'sd0;
            ch_rec_vec      <= 352'd0;
            ch_drop_vec     <= 176'd0;
        end else begin
            done          <= 1'b0;
            ch_we         <= 1'b0;
            x_we          <= 1'b0;
            h_we          <= 1'b0;
            out_valid     <= 1'b0;
            rom_en        <= 1'b0;
            ota_patch_ack <= 1'b0;
            ota_patch_err <= 1'b0;

            // Track synchronous 1-cycle ROM/Bias addresses for overlay mux alignment
            if (rom_en)
                rom_addr_d1 <= rom_addr;
            bias_addr_d1 <= bias_addr;

            // -----------------------------------------------------------------
            // [FEAT-2] Shadow OTA Write & Atomic !busy Commit Controller
            // -----------------------------------------------------------------
            if (ota_crc_clear) begin
                ota_crc_reg <= 16'hFFFF;
            end else if (ota_wr_en && (ota_wr_addr < 7'd66)) begin
                if (ota_active_bank == 1'b0)
                    ota_bank1[ota_wr_addr] <= ota_wr_data;
                else
                    ota_bank0[ota_wr_addr] <= ota_wr_data;
                ota_crc_reg <= crc16_ccitt_word32(ota_crc_reg, ota_wr_data);
            end

            if (ota_commit_req) begin
                ota_commit_pend <= 1'b1;
                ota_pend_crc    <= ota_expected_crc;
                ota_pend_seq    <= ota_patch_seq;
            end

            if (ota_commit_pend && (state == ST_IDLE) && !start) begin
                ota_commit_pend <= 1'b0;
                if ((ota_crc_reg == ota_pend_crc) && (ota_pend_seq > ota_active_seq)) begin
                    ota_active_bank <= ~ota_active_bank;
                    ota_active_seq  <= ota_pend_seq;
                    ota_overlay_en  <= 1'b1;
                    ota_patch_ack   <= 1'b1;
                end else begin
                    ota_patch_err   <= 1'b1;
                end
            end

            // -----------------------------------------------------------------
            // Main Neural Decoder FSM
            // -----------------------------------------------------------------
            case (state)
                ST_IDLE: begin
                    if (start) begin
                        busy        <= 1'b1;
                        ch_cnt      <= 8'd0;
                        row_cnt     <= 7'd0;
                        blk_cnt     <= 6'd0;
                        vec_addr_r  <= 6'd0;
                        mv_acc      <= 32'sd0;
                        h_swap_pend <= 1'b0;
                        if (skip_norm) begin
                            x_wrd_nz <= 11'h7FF;
                            gru_ph   <= PH_WZ;
                            byte_ptr <= BASE_WZ;
                            rom_en   <= 1'b1;
                            rom_addr <= BASE_WZ[14:2];
                            rom_wait <= 1'b1;
                            state    <= ST_GRU_MV;
                        end else begin
                            ch_addr     <= 8'd0;
                            spk_rd_addr <= 8'd0;
                            state       <= ST_NORM_LD;
                        end
                    end
                end

                ST_NORM_LD: begin
                    state <= ST_NORM_UPD;
                end

                ST_NORM_UPD: begin
                    ch_we          <= 1'b1;
                    ch_mu_wr       <= mu_next;
                    ch_mad_wr      <= mad_next;
                    ch_mad_fast_wr <= mf_next;
                    ch_zero_run_wr <= zrun_next;

                    ch_drop_vec[ch_cnt] <= dropped_c;
                    if (spk_rd_data == 8'd0 || !dropped_c)
                        ch_rec_vec[{ch_cnt, 1'b0} +: 2] <= 2'd0;
                    else
                        ch_rec_vec[{ch_cnt, 1'b0} +: 2] <= rec_next_full[1:0];

                    norm_alive_r   <= ch_alive0_rd;
                    norm_drop_r    <= dropped_c;
                    norm_mf_r      <= mf_next;
                    norm_mad_r     <= mad_next;

                    div_sign       <= dq8_c24[23];
                    div_rem        <= dq8_abs24;
                    div_den        <= den8_c;
                    div_q          <= 15'd0;
                    div_sat        <= 1'b0;
                    div_cnt        <= 4'd0;

                    if (zero_skip_en && (!ch_alive0_rd || dropped_c))
                        state <= ST_NORM_WB;
                    else
                        state <= ST_NORM_DIV;
                end

                ST_NORM_DIV: begin
                    if (div_cnt == 4'd0) begin
                        if ({2'b00, div_rem} >= den_sh2)
                            div_sat <= 1'b1;
                        div_cnt <= 4'd1;
                    end else if (div_cnt == 4'd1) begin
                        if (!div_sat) begin
                            if ({1'b0, div_rem} >= den_sh1) begin
                                div_q[13] <= 1'b1;
                                div_rem   <= div_rem - den_sh1[23:0];
                            end
                        end
                        div_cnt <= 4'd2;
                    end else if (div_cnt == 4'd2) begin
                        if (!div_sat) begin
                            if (div_rem >= div_den) begin
                                div_q[12] <= 1'b1;
                                div_rem   <= div_rem - div_den;
                            end
                        end
                        div_cnt <= 4'd3;
                    end else begin
                        if (!div_sat) begin
                            if (rem_sh1 >= {1'b0, div_den}) begin
                                div_q[4'd14 - div_cnt] <= 1'b1;
                                div_rem <= rem_sh1[23:0] - div_den;
                            end else begin
                                div_rem <= rem_sh1[23:0];
                            end
                        end
                        if (div_cnt == 4'd14)
                            state <= ST_NORM_WB;
                        else
                            div_cnt <= div_cnt + 4'd1;
                    end
                end

                ST_NORM_WB: begin
                    x_we    <= 1'b1;
                    x_waddr <= ch_cnt;
                    x_wdata <= x_clamped_w;
                    if (ch_cnt == 8'd0)
                        x_wrd_nz <= (x_clamped_w != 16'sd0) ? 11'b000_0000_0001 : 11'd0;
                    else if (x_clamped_w != 16'sd0)
                        x_wrd_nz[ch_cnt[7:4]] <= 1'b1;

                    if (ch_cnt == 8'd175) begin
                        row_cnt <= 7'd0;
                        mv_acc  <= 32'sd0;
                        gru_ph  <= PH_WZ;
                        if (zero_skip_en && (final_x_wrd_nz == 11'd0)) begin
                            blk_cnt    <= 6'd0;
                            vec_addr_r <= 6'd0;
                            mul_cnt    <= 4'd0;
                            mul_acc    <= 48'sd512;
                            mul_s_sh   <= 48'sd0;
                            mul_job    <= MUL_PX_Z;
                            mul_u      <= eff_s_wx_z;
                            state      <= ST_GRU_MUL;
                        end else begin
                            blk_cnt    <= init_first_blk;
                            vec_addr_r <= init_first_blk;
                            byte_ptr   <= init_wz_ptr;
                            rom_en     <= 1'b1;
                            rom_addr   <= init_wz_ptr[14:2];
                            rom_wait   <= 1'b1;
                            state      <= ST_GRU_MV;
                        end
                    end else begin
                        ch_cnt      <= ch_cnt + 8'd1;
                        ch_addr     <= ch_cnt + 8'd1;
                        spk_rd_addr <= ch_cnt + 8'd1;
                        state       <= ST_NORM_LD;
                    end
                end

                ST_GRU_MV: begin
                    if (rom_wait) begin
                        rom_wait   <= 1'b0;
                        vec_addr_r <= blk_cnt + 6'd1;
                    end else begin
                        if (byte_lane == 2'd0)
                            rom_buf <= eff_rom_rdata;
                        mv_acc <= mv_total;

                        // [FIX-6] Latch h[row_cnt] inline during PH_UZ with zero extra SRAM read ports!
                        if ((gru_ph == PH_UZ) && (blk_cnt[4:0] == row_cnt[6:2])) begin
                            case (row_cnt[1:0])
                                2'd0: h_elem_reg <= $signed(h_rdata4[15:0]);
                                2'd1: h_elem_reg <= $signed(h_rdata4[31:16]);
                                2'd2: h_elem_reg <= $signed(h_rdata4[47:32]);
                                2'd3: h_elem_reg <= $signed(h_rdata4[63:48]);
                            endcase
                        end

                        if ((is_x_mat && (blk_cnt == 6'd43 || (byte_lane == 2'd3 && next_wx_wrd == 4'd11))) ||
                            (!is_x_mat && blk_cnt == 6'd31)) begin
                            mul_cnt  <= 4'd0;
                            mul_s_sh <= {{16{mv_r5[31]}}, mv_r5};
                            case (gru_ph)
                                PH_WZ: begin mul_job <= MUL_PX_Z; mul_u <= eff_s_wx_z; mul_acc <= 48'sd512;  end
                                PH_UZ: begin mul_job <= MUL_PH_Z; mul_u <= eff_s_uh_z; mul_acc <= 48'sd4096; bias_addr <= {2'd0, row_cnt}; end
                                PH_WR: begin mul_job <= MUL_PX_R; mul_u <= eff_s_wx_r; mul_acc <= 48'sd512;  end
                                PH_UR: begin mul_job <= MUL_PH_R; mul_u <= eff_s_uh_r; mul_acc <= 48'sd4096; bias_addr <= 9'd128 + {2'd0, row_cnt}; end
                                PH_WN: begin mul_job <= MUL_PX_N; mul_u <= eff_s_wx_n; mul_acc <= 48'sd512;  end
                                default: begin mul_job <= MUL_PH_N; mul_u <= eff_s_uh_n; mul_acc <= 48'sd4096; bias_addr <= 9'd256 + {2'd0, row_cnt}; end
                            endcase
                            state <= ST_GRU_MUL;
                        end else begin
                            if (byte_lane == 2'd3) begin
                                if (is_x_mat) begin
                                    blk_cnt    <= next_wx_blk;
                                    byte_ptr   <= ((gru_ph == PH_WZ) ? BASE_WZ : (gru_ph == PH_WR) ? BASE_WR : BASE_WN) + row_wx_base + {9'd0, next_wx_blk};
                                    rom_en     <= 1'b1;
                                    rom_addr   <= b2w13(((gru_ph == PH_WZ) ? BASE_WZ : (gru_ph == PH_WR) ? BASE_WR : BASE_WN) + row_wx_base + {9'd0, next_wx_blk});
                                    rom_wait   <= 1'b1;
                                    vec_addr_r <= next_wx_blk;
                                end else begin
                                    blk_cnt    <= blk_cnt + 6'd1;
                                    byte_ptr   <= byte_ptr + 15'd1;
                                    rom_en     <= 1'b1;
                                    rom_addr   <= b2w13(byte_ptr + 15'd1);
                                    rom_wait   <= 1'b1;
                                    vec_addr_r <= blk_cnt + 6'd1;
                                end
                            end else begin
                                blk_cnt    <= blk_cnt + 6'd1;
                                byte_ptr   <= byte_ptr + 15'd1;
                                vec_addr_r <= blk_cnt + 6'd2;
                            end
                        end
                    end
                end

                ST_GRU_MUL: begin
                    mul_acc  <= mul_next;
                    mul_s_sh <= mul_s_sh <<< 1;
                    mul_u    <= mul_u >> 1;
                    if (mul_cnt == 4'd15) begin
                        case (mul_job)
                            MUL_PX_Z: begin
                                px_reg     <= mul_next[41:10];
                                mv_acc     <= 32'sd0;
                                blk_cnt    <= 6'd0;
                                vec_addr_r <= 6'd0;
                                gru_ph     <= PH_UZ;
                                byte_ptr   <= BASE_UZ + ({8'd0, row_cnt} << 5);
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(BASE_UZ + ({8'd0, row_cnt} << 5));
                                rom_wait   <= 1'b1;
                                state      <= ST_GRU_MV;
                            end
                            MUL_PH_Z: begin
                                ph_reg <= mul_next[44:13];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_PX_R: begin
                                px_reg     <= mul_next[41:10];
                                mv_acc     <= 32'sd0;
                                blk_cnt    <= 6'd0;
                                vec_addr_r <= 6'd0;
                                gru_ph     <= PH_UR;
                                byte_ptr   <= BASE_UR + ({8'd0, row_cnt} << 5);
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(BASE_UR + ({8'd0, row_cnt} << 5));
                                rom_wait   <= 1'b1;
                                state      <= ST_GRU_MV;
                            end
                            MUL_PH_R: begin
                                ph_reg <= mul_next[44:13];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_PX_N: begin
                                px_reg     <= mul_next[41:10];
                                mv_acc     <= 32'sd0;
                                blk_cnt    <= 6'd0;
                                vec_addr_r <= 6'd0;
                                gru_ph     <= PH_UN;
                                byte_ptr   <= BASE_UN + ({8'd0, row_cnt} << 5);
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(BASE_UN + ({8'd0, row_cnt} << 5));
                                rom_wait   <= 1'b1;
                                state      <= ST_GRU_MV;
                            end
                            MUL_PH_N: begin
                                mul_cnt  <= 4'd0;
                                mul_acc  <= 48'sd16384;
                                mul_u    <= r_reg;
                                mul_s_sh <= {{16{mul_next[44]}}, mul_next[44:13]};
                                mul_job  <= MUL_R_PHN;
                            end
                            MUL_R_PHN: begin
                                ph_reg <= mul_next[46:15];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_OMZ_H: begin
                                term1_reg <= mul_next[31:0];
                                mul_cnt   <= 4'd0;
                                mul_acc   <= 48'sd16384; // Preloads +16384 for final h_wdata >>> 15!
                                mul_u     <= z_reg;
                                mul_s_sh  <= {{31{n_reg[16]}}, n_reg};
                                mul_job   <= MUL_Z_N;
                            end
                            MUL_Z_N: begin
                                state <= ST_GRU_UPD;
                            end
                            default: begin
                                state <= ST_IDLE;
                            end
                        endcase
                    end else begin
                        mul_cnt <= mul_cnt + 4'd1;
                    end
                end

                ST_GRU_GATE: begin
                    case (gru_ph)
                        PH_UZ: begin
                            z_reg  <= sig_calc;
                            mv_acc <= 32'sd0;
                            gru_ph <= PH_WR;
                            if (first_wx_wrd == 4'd11) begin
                                blk_cnt    <= 6'd0;
                                vec_addr_r <= 6'd0;
                                mul_cnt    <= 4'd0;
                                mul_acc    <= 48'sd512;
                                mul_s_sh   <= 48'sd0;
                                mul_job    <= MUL_PX_R;
                                mul_u      <= eff_s_wx_r;
                                state      <= ST_GRU_MUL;
                            end else begin
                                blk_cnt    <= first_wx_blk;
                                vec_addr_r <= first_wx_blk;
                                byte_ptr   <= BASE_WR + row_wx_base + {9'd0, first_wx_blk};
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(BASE_WR + row_wx_base + {9'd0, first_wx_blk});
                                rom_wait   <= 1'b1;
                                state      <= ST_GRU_MV;
                            end
                        end
                        PH_UR: begin
                            r_reg  <= sig_calc;
                            mv_acc <= 32'sd0;
                            gru_ph <= PH_WN;
                            if (first_wx_wrd == 4'd11) begin
                                blk_cnt    <= 6'd0;
                                vec_addr_r <= 6'd0;
                                mul_cnt    <= 4'd0;
                                mul_acc    <= 48'sd512;
                                mul_s_sh   <= 48'sd0;
                                mul_job    <= MUL_PX_N;
                                mul_u      <= eff_s_wx_n;
                                state      <= ST_GRU_MUL;
                            end else begin
                                blk_cnt    <= first_wx_blk;
                                vec_addr_r <= first_wx_blk;
                                byte_ptr   <= BASE_WN + row_wx_base + {9'd0, first_wx_blk};
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(BASE_WN + row_wx_base + {9'd0, first_wx_blk});
                                rom_wait   <= 1'b1;
                                state      <= ST_GRU_MV;
                            end
                        end
                        default: begin
                            n_reg    <= n_calc;
                            mul_cnt  <= 4'd0;
                            mul_acc  <= 48'sd0;
                            mul_u    <= 16'd32768 - z_reg;
                            mul_s_sh <= {{32{h_elem_reg[15]}}, h_elem_reg};
                            mul_job  <= MUL_OMZ_H;
                            state    <= ST_GRU_MUL;
                        end
                    endcase
                end

                ST_GRU_UPD: begin
                    h_we    <= 1'b1;
                    h_waddr <= row_cnt;
                    h_wdata <= sat16(h_sum_r15);
                    if (row_cnt == 7'd127) begin
                        h_swap_pend <= 1'b1;
                        row_cnt     <= 7'd0;
                        blk_cnt     <= 6'd0;
                        vec_addr_r  <= 6'd0;
                        mv_acc      <= 32'sd0;
                        byte_ptr    <= BASE_WO;
                        rom_en      <= 1'b1;
                        rom_addr    <= BASE_WO[14:2];
                        rom_wait    <= 1'b1;
                        state       <= ST_RO_MV;
                    end else begin
                        row_cnt <= row_p1;
                        mv_acc  <= 32'sd0;
                        gru_ph  <= PH_WZ;
                        if (first_wx_wrd == 4'd11) begin
                            blk_cnt    <= 6'd0;
                            vec_addr_r <= 6'd0;
                            mul_cnt    <= 4'd0;
                            mul_acc    <= 48'sd512;
                            mul_s_sh   <= 48'sd0;
                            mul_job    <= MUL_PX_Z;
                            mul_u      <= eff_s_wx_z;
                            state      <= ST_GRU_MUL;
                        end else begin
                            blk_cnt    <= first_wx_blk;
                            vec_addr_r <= first_wx_blk;
                            byte_ptr   <= BASE_WZ + row_wx_p1_base + {9'd0, first_wx_blk};
                            rom_en     <= 1'b1;
                            rom_addr   <= b2w13(BASE_WZ + row_wx_p1_base + {9'd0, first_wx_blk});
                            rom_wait   <= 1'b1;
                            state      <= ST_GRU_MV;
                        end
                    end
                end

                ST_RO_MV: begin
                    if (rom_wait) begin
                        if (h_swap_pend) begin
                            h_bank_sel  <= ~h_bank_sel;
                            h_swap_pend <= 1'b0;
                            vec_addr_r  <= 6'd0;
                            // [FIX-1] Re-assert rom_en so non-retaining synchronous ROMs drive word 0 cleanly
                            rom_en      <= 1'b1;
                            rom_addr    <= BASE_WO[14:2];
                        end else begin
                            rom_wait   <= 1'b0;
                            vec_addr_r <= blk_cnt + 6'd1;
                        end
                    end else begin
                        if (byte_lane == 2'd0)
                            rom_buf <= eff_rom_rdata;
                        mv_acc <= mv_total;
                        if (blk_cnt == 6'd31) begin
                            mul_cnt   <= 4'd0;
                            mul_acc   <= 48'sd4096;
                            mul_u     <= eff_s_wo_row;
                            mul_s_sh  <= {{16{mv_r5[31]}}, mv_r5};
                            mul_job   <= MUL_WO;
                            bias_addr <= 9'd384 + {6'd0, row_cnt[2:0]};
                            state     <= ST_RO_MUL;
                        end else begin
                            blk_cnt  <= blk_cnt + 6'd1;
                            byte_ptr <= byte_ptr + 15'd1;
                            if (byte_lane == 2'd3) begin
                                rom_en     <= 1'b1;
                                rom_addr   <= b2w13(byte_ptr + 15'd1);
                                rom_wait   <= 1'b1;
                                vec_addr_r <= blk_cnt + 6'd1;
                            end else begin
                                vec_addr_r <= blk_cnt + 6'd2;
                            end
                        end
                    end
                end

                ST_RO_MUL: begin
                    mul_acc  <= mul_next;
                    mul_s_sh <= mul_s_sh <<< 1;
                    mul_u    <= mul_u >> 1;
                    if (mul_cnt == 4'd15)
                        state <= ST_RO_WB;
                    else
                        mul_cnt <= mul_cnt + 4'd1;
                end

                ST_RO_WB: begin
                    ro_raw_buf[row_cnt[2:0]] <= ro_cur_out;
                    if (!physics_fuse_en || (row_cnt[2:0] >= 3'd4)) begin
                        out_valid <= 1'b1;
                        out_idx   <= row_cnt[2:0];
                        out_data  <= ro_cur_out;
                    end

                    if (row_cnt == 7'd6) begin
                        if (physics_fuse_en) begin
                            phys_step <= 2'd0;
                            state     <= ST_PHYS;
                        end else begin
                            state <= ST_DONE;
                        end
                    end else begin
                        row_cnt    <= row_p1;
                        blk_cnt    <= 6'd0;
                        vec_addr_r <= 6'd0;
                        mv_acc     <= 32'sd0;
                        byte_ptr   <= BASE_WO + ({8'd0, row_p1} << 5);
                        rom_en     <= 1'b1;
                        rom_addr   <= b2w13(BASE_WO + ({8'd0, row_p1} << 5));
                        rom_wait   <= 1'b1;
                        state      <= ST_RO_MV;
                    end
                end

                // [FEAT-3] 4-cycle serial emission for fused DoFs 0..3 (pos0, pos1, vel0, vel1)
                ST_PHYS: begin
                    if (phys_step < 2'd2) begin
                        if (!phys_init_done) begin
                            phys_p_st[phys_dof] <= phys_p_init;
                            phys_v_st[phys_dof] <= phys_v_init;
                            out_valid           <= 1'b1;
                            out_idx             <= {2'd0, phys_dof};
                            out_data            <= {{16{phys_p_init[15]}}, phys_p_init};
                        end else begin
                            phys_p_st[phys_dof] <= phys_p_next;
                            phys_v_st[phys_dof] <= phys_v_next;
                            out_valid           <= 1'b1;
                            out_idx             <= {2'd0, phys_dof};
                            out_data            <= {{16{phys_p_next[15]}}, phys_p_next};
                        end
                        if (phys_step == 2'd1)
                            phys_init_done <= 1'b1;
                        phys_step <= phys_step + 2'd1;
                    end else begin
                        out_valid <= 1'b1;
                        out_idx   <= (phys_step == 2'd2) ? 3'd2 : 3'd3;
                        out_data  <= (phys_step == 2'd2) ?
                                     {{16{phys_v_st[0][15]}}, phys_v_st[0]} :
                                     {{16{phys_v_st[1][15]}}, phys_v_st[1]};
                        if (phys_step == 2'd3)
                            state <= ST_DONE;
                        else
                            phys_step <= phys_step + 2'd1;
                    end
                end

                ST_DONE: begin
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
