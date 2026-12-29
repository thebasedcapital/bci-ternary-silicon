#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "Vbci_ternary_soc_top.h"
#include "verilated.h"

struct SimConfig {
    uint32_t n_bins;
    uint32_t zero_skip_en;
    uint32_t physics_fuse_en;
    uint32_t ota_enable;
    uint32_t ota_inject_bin;
    uint32_t ota_patch_seq;
    uint32_t ota_crc16;
};

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc < 2) {
        std::cerr << "Usage: Vbci_ternary_soc_top <sim_dir>\n";
        return 1;
    }
    std::string dir = argv[1];

    SimConfig cfg{};
    {
        std::ifstream f(dir + "/cfg.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    }

    std::vector<uint32_t> rom(7488, 0);
    {
        std::ifstream f(dir + "/weight_rom.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(rom.data()), 29408);
    }

    std::vector<int16_t> bias(512, 0);
    {
        std::ifstream f(dir + "/bias_rom.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(bias.data()), 391 * sizeof(int16_t));
    }

    std::vector<uint32_t> ch_init(176 * 4, 0);
    {
        std::ifstream f(dir + "/ch_init.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(ch_init.data()), 176 * 4 * sizeof(uint32_t));
    }

    std::vector<uint8_t> spk(cfg.n_bins * 176, 0);
    {
        std::ifstream f(dir + "/spikes.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(spk.data()), spk.size());
    }

    std::vector<uint32_t> ota_words(66, 0);
    if (cfg.ota_enable) {
        std::ifstream f(dir + "/ota_words.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(ota_words.data()), 66 * sizeof(uint32_t));
    }

    auto* dut = new Vbci_ternary_soc_top;

    auto tick = [&]() {
        // Strict non-retaining 1-cycle synchronous Mask-ROM with 0xDEADBEEF poison when rom_en == 0
        uint32_t next_rom = dut->rom_en ? ((dut->rom_addr < rom.size()) ? rom[dut->rom_addr] : 0u) : 0xDEADBEEFu;
        int16_t  next_bias = (dut->bias_addr < bias.size()) ? bias[dut->bias_addr] : 0;

        dut->clk = 1;
        dut->eval();
        dut->rom_rdata = next_rom;
        dut->bias_rdata = static_cast<uint16_t>(next_bias);
        dut->clk = 0;
        dut->eval();
    };

    // Reset
    dut->rst_n = 0;
    dut->start = 0;
    dut->skip_norm = 0;
    dut->zero_skip_en = cfg.zero_skip_en;
    dut->physics_fuse_en = cfg.physics_fuse_en;
    dut->host_spk_we = 0;
    dut->host_ch_we = 0;
    dut->ota_crc_clear = 0;
    dut->ota_wr_en = 0;
    dut->ota_commit_req = 0;
    dut->ota_expected_crc = 0;
    dut->ota_patch_seq = 0;
    dut->rom_rdata = 0xDEADBEEFu;
    dut->bias_rdata = 0;
    for (int i = 0; i < 4; ++i) tick();
    dut->rst_n = 1;
    tick();

    // Load 176 x 114-bit channel normalizer SRAM via host_ch_we
    for (int c = 0; c < 176; ++c) {
        dut->host_ch_we = 1;
        dut->host_ch_addr = c;
        dut->host_ch_wdata[0] = ch_init[c * 4 + 0];
        dut->host_ch_wdata[1] = ch_init[c * 4 + 1];
        dut->host_ch_wdata[2] = ch_init[c * 4 + 2];
        dut->host_ch_wdata[3] = ch_init[c * 4 + 3] & 0x3FFFFu;
        tick();
    }
    dut->host_ch_we = 0;
    tick();

    std::vector<int32_t> outputs(cfg.n_bins * 7, 0);
    std::vector<uint32_t> cycles(cfg.n_bins, 0);
    uint32_t ota_ack_seen = 0;
    uint32_t ota_err_seen = 0;
    uint32_t bad_crc_err_seen = 0;
    uint32_t rollback_err_seen = 0;

    for (uint32_t b = 0; b < cfg.n_bins; ++b) {
        for (int c = 0; c < 176; ++c) {
            dut->host_spk_we = 1;
            dut->host_spk_addr = c;
            dut->host_spk_wdata = spk[b * 176 + c];
            tick();
        }
        dut->host_spk_we = 0;

        dut->start = 1;
        tick();
        dut->start = 0;

        uint32_t cyc = 1;
        bool ota_streamed = false;
        uint32_t ota_idx = 0;

        while (!dut->done) {
            if (cfg.ota_enable && b == cfg.ota_inject_bin && !ota_streamed) {
                dut->ota_crc_clear = (cyc == 10) ? 1 : 0;
                if (cyc >= 12 && ota_idx < 66) {
                    dut->ota_wr_en = 1;
                    dut->ota_wr_addr = ota_idx;
                    dut->ota_wr_data = ota_words[ota_idx];
                    ota_idx++;
                } else if (ota_idx == 66) {
                    dut->ota_wr_en = 0;
                    dut->ota_commit_req = 1;
                    dut->ota_expected_crc = cfg.ota_crc16;
                    dut->ota_patch_seq = cfg.ota_patch_seq;
                    ota_streamed = true;
                }
            } else {
                dut->ota_crc_clear = 0;
                dut->ota_wr_en = 0;
                dut->ota_commit_req = 0;
            }

            if (dut->out_valid && dut->out_idx < 7) {
                outputs[b * 7 + dut->out_idx] = static_cast<int32_t>(dut->out_data);
            }
            if (dut->ota_patch_ack) ota_ack_seen = 1;
            if (dut->ota_patch_err) ota_err_seen = 1;

            tick();
            cyc++;
            if (cyc > 100000) {
                std::cerr << "TIMEOUT on bin " << b << "\n";
                return 2;
            }
        }
        if (dut->out_valid && dut->out_idx < 7) {
            outputs[b * 7 + dut->out_idx] = static_cast<int32_t>(dut->out_data);
        }
        if (dut->ota_patch_ack) ota_ack_seen = 1;
        if (dut->ota_patch_err) ota_err_seen = 1;
        cycles[b] = cyc;

        dut->ota_commit_req = 0;
        for (int k = 0; k < 2; ++k) {
            tick();
            if (dut->ota_patch_ack) ota_ack_seen = 1;
            if (dut->ota_patch_err) ota_err_seen = 1;
        }
    }
    uint32_t ota_ovl_at_end = dut->ota_overlay_en ? 1 : 0;

    if (cfg.ota_enable) {
        dut->ota_crc_clear = 1; tick(); dut->ota_crc_clear = 0;
        for (int i = 0; i < 66; ++i) {
            dut->ota_wr_en = 1; dut->ota_wr_addr = i; dut->ota_wr_data = ota_words[i];
            tick();
        }
        dut->ota_wr_en = 0;
        // Bad CRC test
        dut->ota_commit_req = 1;
        dut->ota_expected_crc = cfg.ota_crc16 ^ 0x0001u;
        dut->ota_patch_seq = cfg.ota_patch_seq + 1;
        tick();
        dut->ota_commit_req = 0;
        for (int k = 0; k < 2; ++k) { if (dut->ota_patch_err) bad_crc_err_seen = 1; tick(); }

        // Anti-rollback test
        dut->ota_commit_req = 1;
        dut->ota_expected_crc = cfg.ota_crc16;
        dut->ota_patch_seq = cfg.ota_patch_seq;
        tick();
        dut->ota_commit_req = 0;
        for (int k = 0; k < 2; ++k) { if (dut->ota_patch_err) rollback_err_seen = 1; tick(); }
    }

    {
        std::ofstream f(dir + "/out_q12.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(outputs.data()), outputs.size() * sizeof(int32_t));
    }
    {
        std::ofstream f(dir + "/cycles.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(cycles.data()), cycles.size() * sizeof(uint32_t));
    }
    std::printf("COSIM_DONE bins=%u min_cyc=%u max_cyc=%u ota_ack=%u ota_err=%u ota_ovl=%u bad_crc=%u rollback=%u\n",
                cfg.n_bins,
                *std::min_element(cycles.begin(), cycles.end()),
                *std::max_element(cycles.begin(), cycles.end()),
                ota_ack_seen, ota_err_seen, ota_ovl_at_end, bad_crc_err_seen, rollback_err_seen);

    delete dut;
    return 0;
}
