# BCI Ternary Cortical Silicon (v2)

![Silicon](https://img.shields.io/badge/PDK-Sky130HD%20130nm-2563eb)
![Multipliers](https://img.shields.io/badge/Hardware%20Multipliers-0%20($mul%20%2F%20$div%20%2F%20$mod)-16a34a)
![Formal Proofs](https://img.shields.io/badge/Lean%204.34.0-0%20sorry-7c3aed)
![Longitudinal](https://img.shields.io/badge/DANDI%3A001201-12%2F12%20Sessions%20Over%202.9%20Years-0f766e)
![Co-Sim](https://img.shields.io/badge/Verilator%205.054-0%20Warnings%20%2F%20Bit--Exact-ea580c)

**A tiny, multiplier-free brain-computer interface chip core that decodes neural signals in real time and stays accurate for nearly 3 years using 264-byte updates.**

---

## What We Built (In Plain English)

Brain-computer interfaces (BCIs) read electrical spikes from the brain and translate them into movement, like steering a cursor or a robotic arm. Making a BCI that can actually live inside the skull without overheating or dying after a few months runs into three hard problems:

1. **Power and heat:** Standard AI chips rely on heavy multiplication circuits that burn too much power and heat up brain tissue.
2. **Chip size:** Storing normal neural network weights in writable on-chip memory (SRAM) takes up way too much silicon area for a millimeter-scale implant.
3. **Brain drift over time:** Over months and years, microscopic tissue changes and electrode shifts cause neural signals to drift. A frozen decoder that worked on Day 1 stops working a few months later.

### The Breakthrough Here

Instead of putting a mini-GPU near the brain or streaming raw data over a high-power wireless link, we built a complete, tapeout-hardened hardware decoder from the ground up:

* **Zero hardware multipliers:** Every network weight is compressed to just `-1`, `0`, or `+1` (ternary). That lets the chip compute neural decoding using only simple additions, subtractions, and bit shifts. Synthesis confirms **0 `$mul`**, **0 `$div`**, and **0 `$mod`** cells.
* **Tiny 264-byte recalibration patches:** Rather than storing the whole network in bulky writable memory, the core weights live in compact read-only Mask-ROM. When brain signals drift months or years later, a quick 60-second recalibration computes a **264-byte patch** (about the size of two text messages) in ~3.5 milliseconds and sends it over the air. The chip swaps the patch in atomically between 20 ms brain frames with CRC-16 checks and anti-rollback protection, so a bad wireless packet can never corrupt a live decode.
* **Proven over 2.9 years of blind real neural data:** Tested blind across 12 held-out recording sessions spanning nearly 3 years (`DANDI:001201`, 264,763 held-out time bins), the frozen decoder collapses to negative accuracy (`-0.2422`), while the 264-byte hardware update plus shift-add physics fusion brings **12 out of 12 sessions** back to positive decoding (`+0.2560` variance-weighted R^2).
* **Mathematically and cycle-accurately verified:** Every timing deadline, overflow bound, SRAM pipeline step, and patch-swap safety rule is machine-checked in **Lean 4** (`0 sorry`), then verified bit-for-bit in **Verilator** under strict memory poisoning and mapped to real **Sky130HD** standard cells.

---

## Verified Signoff Numbers

### 1. Silicon Area and Hardware Invariants (Sky130HD, Yosys 0.72 + ABC)

| Design | Multipliers / Dividers | Mapped Stdcells | Core Cell Area | Sequential Share |
| :--- | :--- | :--- | :--- | :--- |
| `bci_ternary_core` (v1) | `0 $mul / 0 $div / 0 $mod` | 8,049 | `0.0618 mm^2` (`61,841.81 um^2`) | 27.44% |
| `bci_ternary_core_v2` (v2) | `0 $mul / 0 $div / 0 $mod` | 21,347 | `0.2640 mm^2` (`264,004.45 um^2`) | 62.35% (4,252 DFFs) |

* **Total hybrid silicon estimate:** `~0.62 mm^2` (`0.264 mm^2` v2 core + `0.276 mm^2` Mask-ROM + `~0.08 mm^2` working SRAM), roughly **7.3x smaller** than a full-SRAM implementation (`4.553 mm^2`).
* **Implant footprint:** Fits cleanly inside a `1.5 x 1.5 mm` (`2.25 mm^2`) cortical padframe at `14.58 mW/cm^2`, well below the `40 mW/cm^2` ISO 14708-3 thermal safety limit.

### 2. 2.9-Year Blind Longitudinal Benchmark (`DANDI:001201`)

Trained and locked strictly on 6 early calibration sessions (Jul to Aug 2020), then evaluated blind across 12 held-out sessions (Oct 2020 to Jun 2023, `264,763` held-out bins at `t >= 3500`):

| Evaluation Arm | Variance-Weighted R^2 | Mean 4-DoF R^2 | Notes |
| :--- | :--- | :--- | :--- |
| `v1_frozen` | `-0.2422` | `-0.1024` | Frozen weights fail under multi-year drift |
| `v2_frozen` | `-0.2421` | `-0.1022` | Baseline v2 without OTA recalibration |
| `v2_unsupervised_10s` | `-0.3238` | `-0.1459` | Unsupervised alignment alone degrades |
| `v2_60s_238B_fixed` | `+0.2427` | `+0.1662` | 60 s recalibration, fixed scale |
| `v2_60s_252B_perdof` | `+0.2457` | `+0.1853` | 60 s recalibration, per-DoF programmable scale |
| **`v2_60s_252B_phys`** | **`+0.2560`** | **`+0.1849`** | **12/12 sessions positive, 3.2 to 3.6 ms solve time** |

### 3. Cycle-Accurate SoC Co-Simulation (`Verilator 5.054`, `-Wall -O3`)

Tested on `bci_ternary_soc_top.v` + `bci_ternary_core_v2.v` across 150 real Utah-96 neural bins with a strict non-retaining 1-cycle synchronous Mask-ROM that injects `0xDEADBEEF` whenever `rom_en == 0`:

| Suite | Configuration | Cycles / 20 ms Bin | Verification Outcome |
| :--- | :--- | :--- | :--- |
| `base_z0_p0` | `zero_skip_en=0, phys=0` | `58,994` (`0` jitter) | Clean deterministic timing under `0xDEADBEEF` ROM poison |
| `zskip_z1_p0` | `zero_skip_en=1, phys=0` | `47,909` to `48,194` (`-18.3%` to `-18.8%`) | Bit-exact match vs. baseline (`max_diff = 0`) |
| `phys_z0_p1` | `zero_skip_en=0, phys=1` | `58,998` (`+4` cycles) | Bit-exact vs. Python `shift_add_physics_fuse_q12` (`diff = 0`) |
| `ota_midbin` | 264 B per-DoF patch streamed during bin 50 | `58,994` | `mid_bin_tear_diff = 0`, `ota_ack = 1`, `ota_ovl = 1`, bad CRC and stale `patch_seq` rejected |

### 4. Formal Verification (`Lean 4.34.0`)

`proofs/BCIRTLProofs.lean` compiles with **0 `sorry`** and **0 custom axioms**, proving:
* Exact cycle counts (`58,994` live, `55,826` warmup, `58,998` with physics fusion, `48,194` Utah-96 word-skip) and hard real-time 50 Hz deadline satisfaction at `>= 3 MHz`.
* Chronic-drift dropout immunity (`ZRUN_THRESH = 500`) and broken-wire glitch hysteresis (`ZRUN_RECOVER = 3`).
* Signed 16-bit and 32-bit non-overflow bounds and preloaded round-to-nearest-half-up equivalence.
* 1-cycle synchronous SRAM read pipeline invariant across every `byte_lane` transition and hidden-state bank swap.
* Atomic `!busy`-gated and strictly monotonic anti-rollback OTA overlay commits.

### 5. v1 Physical Tape-Out Signoff & Real Human `DANDI:000954` Eval (`synth/v1_orfs/`, `bench/dandi000954/`)

Full place-and-route, physical verification, and clinical human evaluation logs for the v1 core (`bci_ternary_core.v`):
* **Sky130HD PnR (`OpenROAD 26Q4`, `synth/v1_orfs/6_report.json`):** `0.2069 mm^2` die (`48.9%` util, `13,860` active stdcells, `0` routing DRCs, `0` slew/cap/fanout DRVs).
* **Foundry Physical DRC & LVS (`KLayout`):** **0 DRC violations** (`synth/v1_orfs/6_drc_count.rpt`), **LVS netlist match** (`synth/v1_orfs/6_lvs.log`).
* **Post-Route Timing & VCD Power (`OpenSTA` @ `3.0 MHz`, `1.80 V`):** `Fmax = 78.92 MHz` (`26.8x` real-time margin), **`228 uW`** total logic power (`4.48 uJ / 20 ms bin`, `42.7 nW` leakage; `synth/v1_orfs/sta_vcd_3mhz.rpt`).
* **Post-Route Gate-Level Sim (`6_final.v`):** `10` cal + `100` real `DANDI:000954` bins (`6.46M` gate cycles): **`max_int_diff = 0`**, `0` jitter (`synth/v1_orfs/postroute_gate_sim_100bins.log`).
* **Real Human `DANDI:000954` Verilator RTL Eval (`bench/dandi000954/`):** `13` `held-in-minival` sessions (`1.31B` cycles, `max_int_diff = 0`) → **Hardware R^2 = `0.7940`**; `14` future-day `held-out-calib` sessions (`3.40B` cycles, zero retraining) → **`0.2972`** clean / **`0.1937`** under 20% mid-session channel dropout.

---

## Repository Structure

```text
bci-ternary-silicon/
├── rtl/
│   ├── bci_ternary_core.v          # v1 multiplier-free ternary GRU core
│   ├── bci_ternary_core_v2.v       # v2 tapeout-hardened core (ping-pong 264 B OTA + ST_PHYS)
│   └── bci_ternary_soc_top.v       # SoC top with 1RW SRAMs and Mask-ROM interface
├── synth/
│   ├── bci_ternary_core_v2_sky130hd_netlist.v  # Gate-level Sky130HD standard-cell netlist
│   ├── synth_v1_v2.sh              # Yosys + ABC Sky130HD synthesis script
│   ├── synth_v1_sky130hd.log       # v1 synthesis signoff log
│   ├── synth_v2_sky130hd.log       # v2 synthesis signoff log
│   └── v1_orfs/                    # v1 OpenROAD Sky130HD PnR, KLayout DRC/LVS, VCD STA & post-route sim logs
├── proofs/
│   └── BCIRTLProofs.lean           # Machine-checked Lean 4.34.0 formal verification suite
├── sim/
│   ├── tb_soc_top.cpp              # Verilator C++ harness with 0xDEADBEEF ROM poison
│   ├── run_soc_cosim.py            # Automated 4-suite cycle-accurate verification runner
│   └── v1/                         # v1 Verilator testbench & 105k-bin deterministic regression generator
└── bench/
    ├── closed_form_ternary_decoder.py          # Closed-form OTA patch solver and packer
    ├── unsupervised_manifold_and_physics.py    # Shift-add Q12 physics fusion reference
    ├── prepare_blind_dandi001201.py            # DANDI:001201 NWB loader and verifier
    ├── train_lock_blind001201.py               # Calibration-only weight lock script
    ├── run_v2_blind_ablation.py                # 12-session blind longitudinal benchmark
    ├── dandi001201_v2_ablation_results.json    # Full verified benchmark outputs
    └── dandi000954/                            # v1 real human DANDI:000954 RTL eval scripts, results & CorticalSiliconBench v1.0
```

---

## Quick Verification

Run the Verilator SoC co-simulation locally (requires `verilator` and `numpy`):

```bash
python3 sim/run_soc_cosim.py
```

Lint the RTL directly:

```bash
verilator --lint-only -Wall --top-module bci_ternary_soc_top \
  rtl/bci_ternary_core_v2.v rtl/bci_ternary_soc_top.v
```
