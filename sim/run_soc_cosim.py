#!/usr/bin/env python3
"""Cycle-accurate Verilator verification of `bci_ternary_soc_top.v`."""
import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from closed_form_ternary_decoder import build_ota_overlay_words, pack_ternary_rows
from unsupervised_manifold_and_physics import shift_add_physics_fuse_q12


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Verilator co-sim on bci_ternary_soc_top.v")
    parser.add_argument("--npz", type=Path, default=None, help="Optional Utah-96 .npz spike cache")
    parser.add_argument("--bins", type=int, default=150, help="Number of 20 ms bins to simulate")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional build/sim directory")
    args = parser.parse_args()

    sim_root = args.work_dir if args.work_dir else Path(tempfile.mkdtemp(prefix="soc_v2_cosim_"))
    sim_root.mkdir(parents=True, exist_ok=True)
    rtl_dir = ROOT / "rtl"
    sim_dir = ROOT / "sim"

    cmd = [
        "verilator", "--cc", "--exe", "--build", "-j", "4", "-Wall",
        "-CFLAGS", "-O3",
        "--top-module", "bci_ternary_soc_top",
        str(rtl_dir / "bci_ternary_core_v2.v"),
        str(rtl_dir / "bci_ternary_soc_top.v"),
        str(sim_dir / "tb_soc_top.cpp"),
        "--Mdir", str(sim_root / "obj_dir"),
    ]
    print("Building Vbci_ternary_soc_top...", flush=True)
    subprocess.run(cmd, check=True)
    exe = sim_root / "obj_dir" / "Vbci_ternary_soc_top"

    n_bins = args.bins
    rng = np.random.default_rng(42)
    spk_176 = np.zeros((n_bins, 176), dtype=np.uint8)
    if args.npz is not None and args.npz.exists():
        npz = np.load(args.npz)
        raw_key = [k for k in npz.keys() if npz[k].ndim == 2 and npz[k].shape[1] >= 96][0]
        raw_spk = np.clip(np.round(npz[raw_key][:n_bins, :96]), 0, 255).astype(np.uint8)
        spk_176[:, :96] = raw_spk[:n_bins]
    else:
        spk_176[:, :96] = np.clip(rng.poisson(0.8, size=(n_bins, 96)), 0, 255).astype(np.uint8)

    rom_mats = [rng.integers(-1, 2, size=s, dtype=np.int8) for s in [
        (128, 176), (128, 176), (128, 176), (128, 128), (128, 128), (128, 128), (7, 128)
    ]]
    for m in rom_mats[:3]:
        m[:, 96:] = 0
    rom_bytes = b"".join(pack_ternary_rows(m).tobytes() for m in rom_mats)
    assert len(rom_bytes) == 29408
    bias_q12 = rng.integers(-512, 512, size=391, dtype=np.int16)

    mu_f = spk_176[:50].mean(axis=0)
    mad_f = np.abs(spk_176[:50] - mu_f).mean(axis=0)
    imu = np.round(mu_f * 65536.0).astype(np.int32)
    imad = np.maximum(3932, np.round(mad_f * 65536.0).astype(np.int32))
    alv = np.zeros(176, dtype=np.uint8)
    alv[:96] = (spk_176[:50, :96].sum(axis=0) > 0).astype(np.uint8)
    wact = np.zeros(176, dtype=np.uint8)
    wact[:96] = ((spk_176[:50, :96] > 0).mean(axis=0) >= 0.05).astype(np.uint8)

    ch_init = np.zeros((176, 4), dtype=np.uint32)
    for c in range(176):
        val = (
            (int(alv[c]) << 113)
            | (int(wact[c]) << 112)
            | ((int(imu[c]) & 0xFFFFFFFF) << 80)
            | ((int(imad[c]) & 0xFFFFFFFF) << 48)
            | ((int(imad[c]) & 0xFFFFFFFF) << 16)
            | 0
        )
        for w in range(4):
            ch_init[c, w] = (val >> (32 * w)) & 0xFFFFFFFF

    wo_ota = rng.integers(-1, 2, size=(7, 128), dtype=np.int8)
    bo_ota = np.array([120, -85, 45, -30, 0, 0, 0], dtype=np.int16)
    s_wo_ota = np.array([3937, 4867, 2710, 2804, 2942, 2942, 2942], dtype=np.uint16)
    ota_words, ota_crc = build_ota_overlay_words(pack_ternary_rows(wo_ota).tobytes(), bo_ota, s_wo_7=s_wo_ota)

    def run_case(name: str, zero_skip: int, phys: int, ota: int, inject_bin: int = 50):
        cdir = sim_root / name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "cfg.bin").write_bytes(struct.pack("<7I", n_bins, zero_skip, phys, ota, inject_bin, 1, ota_crc))
        (cdir / "weight_rom.bin").write_bytes(rom_bytes)
        (cdir / "bias_rom.bin").write_bytes(bias_q12.tobytes())
        (cdir / "ch_init.bin").write_bytes(ch_init.tobytes())
        (cdir / "spikes.bin").write_bytes(spk_176.tobytes())
        if ota:
            (cdir / "ota_words.bin").write_bytes(ota_words.tobytes())
        res = subprocess.run([str(exe), str(cdir)], capture_output=True, text=True, check=True)
        print(f"[{name}] {res.stdout.strip()}", flush=True)
        y = np.frombuffer((cdir / "out_q12.bin").read_bytes(), dtype=np.int32).reshape(n_bins, 7)
        cyc = np.frombuffer((cdir / "cycles.bin").read_bytes(), dtype=np.uint32)
        return y, cyc

    y_base, cyc_base = run_case("base_z0_p0", zero_skip=0, phys=0, ota=0)
    y_z1, cyc_z1 = run_case("zskip_z1_p0", zero_skip=1, phys=0, ota=0)
    y_phys, cyc_phys = run_case("phys_z0_p1", zero_skip=0, phys=1, ota=0)
    y_ota, _ = run_case("ota_midbin", zero_skip=0, phys=0, ota=1, inject_bin=50)

    diff_zskip = int(np.max(np.abs(y_base - y_z1)))
    pf_pos, pf_vel = shift_add_physics_fuse_q12(y_base[:, :2], y_base[:, 2:4])
    diff_phys_pos = int(np.max(np.abs(y_phys[:, :2] - pf_pos)))
    diff_phys_vel = int(np.max(np.abs(y_phys[:, 2:4] - pf_vel)))
    diff_phys_tail = int(np.max(np.abs(y_phys[:, 4:] - y_base[:, 4:])))
    mid_bin_tear = int(np.max(np.abs(y_ota[:51] - y_base[:51])))
    post_ota_changed = int(np.max(np.abs(y_ota[51:] - y_base[51:])))

    print("\n=== SOC TOP VERILATOR VERIFICATION SUMMARY ===")
    print(f"  base_z0_p0 cycles : {int(cyc_base.min())}..{int(cyc_base.max())} (jitter={int(cyc_base.max()-cyc_base.min())})")
    print(f"  zskip_z1_p0 cycles: {int(cyc_z1.min())}..{int(cyc_z1.max())} (mean={cyc_z1.mean():.1f}, -{100*(1-cyc_z1.mean()/cyc_base.mean()):.2f}%), max_diff={diff_zskip}")
    print(f"  phys_z0_p1 cycles : {int(cyc_phys.min())}..{int(cyc_phys.max())} (+{int(cyc_phys.min()-cyc_base.min())} cyc), diff_pos={diff_phys_pos}, diff_vel={diff_phys_vel}, diff_tail={diff_phys_tail}")
    print(f"  ota_midbin (bin50): mid_bin_tear_diff={mid_bin_tear}, post_ota_max_delta={post_ota_changed}")
    assert diff_zskip == 0
    assert diff_phys_pos == 0 and diff_phys_vel == 0 and diff_phys_tail == 0
    assert mid_bin_tear == 0 and post_ota_changed > 0
    print("ALL_SOC_TOP_ASSERTIONS_PASSED")


if __name__ == "__main__":
    main()
