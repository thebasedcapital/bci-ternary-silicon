<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tbc-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tbc-banner-light.svg">
  <img alt="bci-ternary-silicon — Multiplier-free ternary GRU cortical decoder in Sky130HD" src="docs/assets/tbc-banner-light.svg" width="100%">
</picture>

<br>

**A multiplier-free cortical BCI decoder core in Sky130HD silicon—designed to run inside the thermal and area envelope of an intracranial implant, and stay accurate across nearly three years of neural drift with 264-byte updates.**

---

## Why This Exists

An implantable brain-computer interface operates inside three tight physical limits:

- **Power and heat.** Active neural tissue tolerates very little dissipation (`40 mW/cm²` ISO 14708-3 ceiling). Conventional multiply-accumulate arrays and high-bandwidth raw spike radios spend most of their budget before decoding begins.
- **Silicon area.** Storing a full recurrent decoder in writable on-chip SRAM dominates a millimeter-scale die.
- **Chronic biological drift.** Electrode impedance shifts and tissue remodeling change firing statistics over months and years. A frozen model that decodes cleanly on Day 1 routinely drops below zero R² within a season.

`bci-ternary-silicon` addresses all three constraints at the RTL level—without floating-point hardware, without hardware multipliers, and without rewriting core weights on-chip.

---

## Architecture

### Zero Multipliers, Zero Dividers
Every recurrent weight is restricted to `{-1, 0, +1}` (1.58-bit ternary). Matrix-vector products reduce to signed accumulation and arithmetic shifts. Yosys synthesis confirms **`0 $mul`**, **`0 $div`**, and **`0 $mod`** cells across both v1 and v2 cores.

### Mask-ROM Core with 264-Byte Atomic Updates (v2)
Instead of placing the entire GRU in writable SRAM, the frozen ternary weights live in dense read-only Mask-ROM. When neural recordings drift, 60 seconds of recalibration fits a **264-byte readout overlay** on the host in `3.2–3.6 ms` and streams it over the air into a shadow bank. The hardware validates CRC-16 and a strictly monotonic sequence counter (`patch_seq`), then swaps the overlay atomically between 20 ms neural bins while `!busy`—preventing mid-frame tearing and rejecting corrupted or replayed packets.

### Verified from Formal Invariants to Physical Layout
Timing deadlines, fixed-point overflow bounds, restoring division, 1-cycle synchronous SRAM read pipelines, and atomic OTA swap safety are proved in **Lean 4.34.0** (`0 sorry`, `0` custom axioms), verified cycle-for-cycle in **Verilator 5.054**, and mapped to **Sky130HD** standard cells.

---

## Verified Results

### 1. Silicon Synthesis and Physical Signoff (`Sky130HD`, 130 nm)

| Stage / Core | Tool | Verified Result | Artifact |
|---|---|---|---|
| **v1 RTL Arithmetic Audit** | Yosys `0.66` | `0 $mul`, `0 $div`, `0 $mod` (`567` RTL cells) | `synth/v1_orfs/yosys_rtl_stat.txt` |
| **v1 Standard-Cell Synthesis** | Yosys `0.72` + ABC | `8,049` cells, `0.0618 mm²` (`61,841.81 µm²`), `27.44%` seq | `synth/synth_v1_sky130hd.log` |
| **v1 Place & Route (GDSII)** | OpenROAD `26Q4` | `0.2069 mm²` die, `48.9%` util, `13,860` cells, `0` DRCs / DRVs | `synth/v1_orfs/6_report.json` |
| **v1 Physical DRC & LVS** | KLayout | **0 DRC violations**, **LVS netlist match** | `synth/v1_orfs/6_drc_count.rpt`, `6_lvs.log` |
| **v1 Post-Route Timing & Power** | OpenSTA + VCD @ `3.0 MHz`, `1.80 V` | `Fmax = 78.92 MHz` (`26.8×` RT), **`228 µW`** (`4.48 µJ / bin`, `42.7 nW` leak) | `synth/v1_orfs/sta_vcd_3mhz.rpt` |
| **v1 Post-Route Gate Sim** | Verilator `5.054` (`6_final.v`) | `10` cal + `100` real `DANDI:000954` bins (`6.46M` cycles): `max_int_diff = 0` | `synth/v1_orfs/postroute_gate_sim_100bins.log` |
| **v2 Standard-Cell Synthesis** | Yosys `0.72` + ABC | `0 $mul / $div / $mod`, `21,347` cells, `0.2640 mm²` (`62.35%` seq, `4,252` DFFs) | `synth/synth_v2_sky130hd.log` |

Combining the synthesized v2 core (`0.264 mm²`), Mask-ROM (`0.276 mm²`), and working SRAM (`~0.08 mm²`) gives an estimated **`~0.62 mm²` hybrid silicon footprint**—about `7.3×` smaller than a full-SRAM implementation (`4.553 mm²`), fitting inside a `1.5 × 1.5 mm` padframe at `14.58 mW/cm²`.

### 2. 2.9-Year Blind Longitudinal Benchmark (`DANDI:001201`)

Core weights were trained and locked strictly on 6 early calibration sessions (`Jul–Aug 2020`), then evaluated blind on 12 held-out sessions spanning `Oct 2020` to `Jun 2023` (`264,763` held-out 20 ms bins at `t >= 3500`, 4-DoF finger kinematics):

| Evaluation Arm | Variance-Weighted R² | Mean 4-DoF R² | Notes |
|---|---:|---:|---|
| `v1_frozen` | `-0.2422` | `-0.1024` | Frozen weights fail under multi-year drift |
| `v2_frozen` | `-0.2421` | `-0.1022` | Uncalibrated v2 baseline |
| `v2_unsupervised_10s` | `-0.3238` | `-0.1459` | Unsupervised 10 s alignment alone degrades |
| `v2_60s_238B_fixed` | `+0.2427` | `+0.1662` | 60 s recalibration, fixed scale |
| `v2_60s_252B_perdof` | `+0.2457` | `+0.1853` | 60 s recalibration, per-DoF programmable scale |
| **`v2_60s_252B_phys`** | **`+0.2560`** | **`+0.1849`** | **12 / 12 sessions positive; `3.21–3.57 ms` solve time** |

Full per-session results across all 12 horizons (`+1.5` to `+34.5` months) live in [`bench/dandi001201_v2_ablation_results.json`](bench/dandi001201_v2_ablation_results.json).

### 3. Real Human Intracortical RTL Signoff (`DANDI:000954`, v1)

Streamed as raw 176-channel `uint8` spike counts directly through the unmodified Verilator RTL (`bci_ternary_core.v`):

| Split (`sub-HumanPitt`) | Sessions | Simulated Cycles | Bit-Exactness | Hardware R² |
|---|---:|---:|---|---:|
| `held-in-minival` (6 clinical days) | 13 | `1,306,706,060` | `max_int_diff = 0`, `0` jitter (`58,993` cyc/bin) | **`0.7940`** (vs. `0.7993` float-QAT) |
| `held-out-calib` (+6 to +20 days, zero retraining) | 14 | `1,699,872,570` | `max_int_diff = 0`, `0` jitter | **`0.2972`** (all 7 days positive) |
| `held-out-calib` + sudden 20% channel dropout | 14 | `1,699,872,570` | `max_int_diff = 0`, `0` jitter | **`0.1937`** |

### 4. Cycle-Accurate SoC Co-Simulation (`Verilator 5.054`, v2)

Verified on `bci_ternary_soc_top.v` + `bci_ternary_core_v2.v` across 150 real Utah-96 neural bins with a non-retaining 1-cycle synchronous Mask-ROM that drives `0xDEADBEEF` whenever `rom_en == 0`:

| Suite | Configuration | Cycles / 20 ms Bin | Outcome |
|---|---|---:|---|
| `base_z0_p0` | `zero_skip_en=0, phys=0` | `58,994` (`0` jitter) | Deterministic timing under `0xDEADBEEF` ROM poison |
| `zskip_z1_p0` | `zero_skip_en=1, phys=0` | `47,909–48,194` (`-18.3%` to `-18.8%`) | Bit-exact vs. baseline (`max_diff = 0`) |
| `phys_z0_p1` | `zero_skip_en=0, phys=1` | `58,998` (`+4` cycles) | Bit-exact vs. Python Q12 reference (`diff = 0`) |
| `ota_midbin` | 264 B patch streamed during bin 50 | `58,994` | `mid_bin_tear_diff = 0`, `ota_ack = 1`; bad CRC & stale `patch_seq` rejected |

### 5. Formal Verification (`Lean 4.34.0`)

[`proofs/BCIRTLProofs.lean`](proofs/BCIRTLProofs.lean) compiles with **`0 sorry`** and **`0` custom axioms**, machine-checking:
- Exact cycle counts (`58,994` live, `55,826` warmup, `58,998` with physics fusion, `48,194` Utah-96 word-skip) and 50 Hz deadline satisfaction at `>= 3.0 MHz`.
- Chronic dropout immunity (`ZRUN_THRESH = 500`) and broken-wire hysteresis (`ZRUN_RECOVER = 3`).
- Signed 16-bit and 32-bit non-overflow bounds and round-to-nearest-half-up equivalence.
- 1-cycle synchronous SRAM pipeline invariants across `byte_lane` transitions and hidden-state bank swaps.
- Atomic `!busy`-gated, strictly monotonic anti-rollback OTA overlay commits.

---

## Scope and Limits

- **v1 vs. v2 physical signoff.** Full OpenROAD place-and-route, KLayout DRC/LVS, VCD switching power (`228 µW`), and post-route gate-level simulation are completed for `bci_ternary_core.v` (v1). For `bci_ternary_core_v2.v`, Sky130HD standard-cell synthesis, Verilator SoC co-simulation, Lean 4 proofs, and the 2.9-year blind `DANDI:001201` evaluation are complete; full v2 physical PnR and post-route power extraction are next.
- **Offline open-loop data.** All neural accuracy results are measured offline on public DANDI recordings (`sub-HumanPitt` in `DANDI:000954` and `sub-Monkey-N` in `DANDI:001201`), not closed-loop implants.

---

## Repository Layout

```text
bci-ternary-silicon/
├── rtl/
│   ├── bci_ternary_core.v                       # v1 multiplier-free ternary GRU core
│   ├── bci_ternary_core_v2.v                    # v2 core (ping-pong 264 B OTA + Q12 physics fusion)
│   └── bci_ternary_soc_top.v                    # SoC top with 1RW SRAMs and Mask-ROM interface
├── synth/
│   ├── bci_ternary_core_v2_sky130hd_netlist.v   # Synthesized Sky130HD v2 gate-level netlist
│   ├── synth_v1_v2.sh                           # Yosys + ABC Sky130HD synthesis script
│   ├── synth_v1_sky130hd.log                    # v1 synthesis log
│   ├── synth_v2_sky130hd.log                    # v2 synthesis log
│   └── v1_orfs/                                 # v1 OpenROAD PnR, KLayout DRC/LVS, VCD STA & gate-sim logs
├── proofs/
│   └── BCIRTLProofs.lean                        # Lean 4.34.0 formal verification suite (0 sorry)
├── sim/
│   ├── tb_soc_top.cpp                           # Verilator v2 SoC testbench (0xDEADBEEF ROM poison)
│   ├── run_soc_cosim.py                         # 4-suite automated v2 co-simulation runner
│   └── v1/                                      # v1 Verilator testbench & 105k-bin regression generator
└── bench/
    ├── closed_form_ternary_decoder.py           # Closed-form 264 B OTA patch solver & packer
    ├── unsupervised_manifold_and_physics.py     # Shift-add Q12 physics fusion reference
    ├── prepare_blind_dandi001201.py             # SHA-256 verified DANDI:001201 loader
    ├── train_lock_blind001201.py                # Calibration-only weight lock script
    ├── run_v2_blind_ablation.py                 # 12-session blind longitudinal benchmark
    ├── dandi001201_v2_ablation_results.json     # Verified 2.9-year benchmark outputs
    └── dandi000954/                             # Real human DANDI:000954 RTL eval scripts & results
```

---

## Verification

Run the 4-suite v2 Verilator SoC co-simulation (requires `verilator` and `numpy`):

```bash
python3 sim/run_soc_cosim.py
```

Lint the SoC RTL with strict warnings:

```bash
verilator --lint-only -Wall --top-module bci_ternary_soc_top \
  rtl/bci_ternary_core_v2.v rtl/bci_ternary_soc_top.v
```

Related TBC Research work: [`neural-decompile`](https://github.com/thebasedcapital/neural-decompile) (streaming Rust decoders & certified RNN/FSM extraction) · [`human-bci-bench`](https://github.com/thebasedcapital/human-bci-bench) (clinical human BCI benchmarks).
