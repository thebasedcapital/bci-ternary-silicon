# BCI Ternary Cortical Silicon v2 Signoff Package

Multiplier-free (`0 $mul`, `0 $div`, `0 $mod`) ternary GRU neural decoder RTL, Sky130HD standard-cell synthesis signoff, Lean 4 formal proofs, cycle-accurate SoC Verilator co-simulation, and full 12-session `DANDI:001201` (2.9-year blind longitudinal) evaluation.

## Directory Layout

- `rtl/` — `bci_ternary_core.v` (v1), `bci_ternary_core_v2.v` (v2), `bci_ternary_soc_top.v` (SoC wrapper with 1RW SRAMs + Mask-ROM interface)
- `synth/` — `bci_ternary_core_v2_sky130hd_netlist.v`, `synth_v1_v2.sh`, `synth_v1_sky130hd.log`, `synth_v2_sky130hd.log`
- `proofs/` — `BCIRTLProofs.lean` (Lean 4.34.0, `0 sorry`, `0 custom axioms`)
- `sim/` — `tb_soc_top.cpp`, `run_soc_cosim.py` (Verilator `-Wall -O3` cycle-accurate co-sim with `0xDEADBEEF` non-retaining Mask-ROM poison)
- `bench/` — `closed_form_ternary_decoder.py`, `unsupervised_manifold_and_physics.py`, `prepare_blind_dandi001201.py`, `train_lock_blind001201.py`, `run_v2_blind_ablation.py`, `dandi001201_v2_ablation_results.json`

## Verified Signoff Metrics

### 1. Sky130HD Synthesis (`Yosys 0.72 + ABC`, `sky130_fd_sc_hd__tt_025C_1v80.lib`)
- **v1 (`bci_ternary_core`)**: `0 $mul / 0 $div / 0 $mod`, `8,049` stdcells, `61,841.81 µm²` (`0.0618 mm²`)
- **v2 (`bci_ternary_core_v2`)**: `0 $mul / 0 $div / 0 $mod`, `21,347` stdcells, `264,004.45 µm²` (`0.2640 mm²`; `62.35%` sequential including `2×264 B` ping-pong OTA overlay + `ST_PHYS`)
- **Full Hybrid Silicon Estimate**: `~0.62 mm²` (`0.264 mm²` core + `0.276 mm²` Mask-ROM + `~0.08 mm²` working SRAM), fitting inside a `1.5 × 1.5 mm` (`2.25 mm²`) padframe

### 2. Verilator SoC Co-Simulation (`bci_ternary_soc_top.v`, 150 real Utah-96 bins)
- `base_z0_p0`: `58,994` cycles/bin (`0` jitter) under strict `rom_en=0 -> 0xDEADBEEF` poison
- `zskip_z1_p0`: `47,909` cycles/bin (`-18.79%`), `max_diff = 0` vs. baseline
- `phys_z0_p1`: `58,998` cycles/bin (`+4` cyc), bit-exact vs. `shift_add_physics_fuse_q12` (`diff_pos = diff_vel = diff_tail = 0`)
- `ota_midbin`: mid-bin 264 B per-DoF `S_WO` patch (`mid_bin_tear_diff = 0`, `ota_ack = 1`, `ota_ovl = 1`, `post_ota_max_delta = 8128`, `bad_crc = 1`, `rollback = 1`)

### 3. `DANDI:001201` 2.9-Year Blind Longitudinal Benchmark (`12` held-out sessions, `264,763` bins `t >= 3500`)
- `v1_frozen`: `vw-R² = -0.2422`, `mean-4DoF = -0.1024`
- `v2_frozen`: `vw-R² = -0.2421`, `mean-4DoF = -0.1022`
- `v2_unsupervised_10s`: `vw-R² = -0.3238`, `mean-4DoF = -0.1459`
- `v2_60s_238B_fixed`: `vw-R² = +0.2427`, `mean-4DoF = +0.1662`
- `v2_60s_252B_perdof`: `vw-R² = +0.2457`, `mean-4DoF = +0.1853`
- `v2_60s_252B_phys`: `vw-R² = +0.2560`, `mean-4DoF = +0.1849` (`12/12` sessions positive, `3.2–3.6 ms` solve latency)
