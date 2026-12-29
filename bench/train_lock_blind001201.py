#!/usr/bin/env python3
"""
Stage 1 (STRICT PRE-UNSEAL): Train & cryptographically lock 1.58-bit Ternary GRU
ROM weights on DANDI:001201 `calib` (Jul-Aug 2020, 6 sessions) ONLY.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import prepare_blind_dandi001201 as pb

C_CH = 176
H_DIM = 128
OUT_D = 7
N_CAL_WARMUP = 100
MAD_FLOOR_Q16 = 3932

S_WX_Z = 2669 / 32768.0
S_WX_R = 3225 / 32768.0
S_WX_N = 2301 / 32768.0
S_UH_Z = 3518 / 32768.0
S_UH_R = 3852 / 32768.0
S_UH_N = 3123 / 32768.0
S_WO = 2942 / 32768.0


def pwl_sigmoid(x: torch.Tensor) -> torch.Tensor:
    ax = torch.abs(x)
    pos = torch.where(
        ax < 1.0,
        0.5 + 0.25 * ax,
        torch.where(
            ax < 2.5,
            0.75 + 0.125 * (ax - 1.0),
            torch.where(
                ax < 4.5,
                0.9375 + 0.03125 * (ax - 2.5),
                torch.ones_like(ax),
            ),
        ),
    )
    return torch.where(x < 0.0, 1.0 - pos, pos)


def gru_scan(px_z, px_r, px_n, uz_t, ur_t, un_t):
    B, T, H = px_z.shape
    h = torch.zeros((B, H), dtype=px_z.dtype, device=px_z.device)
    hs = []
    for t in range(T):
        z = pwl_sigmoid(px_z[:, t] + torch.mm(h, uz_t) * S_UH_Z)
        r = pwl_sigmoid(px_r[:, t] + torch.mm(h, ur_t) * S_UH_R)
        pre_n = torch.clamp(px_n[:, t] + r * (torch.mm(h, un_t) * S_UH_N), -4.5, 4.5)
        n = 2.0 * pwl_sigmoid(2.0 * pre_n) - 1.0
        h = (1.0 - z) * h + z * n
        hs.append(h)
    return torch.stack(hs, dim=1)


def ste_ternary(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().mean().clamp(min=1e-5)
    w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return w + (w_q - w).detach()


class HardwareMatchedTernaryGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.wz = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.wr = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.wn = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.uz = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.ur = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.un = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.wo = nn.Parameter(torch.randn(OUT_D, H_DIM) * 0.09)
        self.bz = nn.Parameter(torch.full((H_DIM,), -1.0))
        self.br = nn.Parameter(torch.zeros(H_DIM))
        self.bn = nn.Parameter(torch.zeros(H_DIM))
        self.bo = nn.Parameter(torch.zeros(OUT_D))

    def ternary_weights(self):
        return tuple(ste_ternary(w) for w in (self.wz, self.wr, self.wn, self.uz, self.ur, self.un, self.wo))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wz, wr, wn, uz, ur, un, wo = self.ternary_weights()
        px_z = (x @ wz.t()) * S_WX_Z + self.bz
        px_r = (x @ wr.t()) * S_WX_R + self.br
        px_n = (x @ wn.t()) * S_WX_N + self.bn
        h_seq = gru_scan(px_z, px_r, px_n, uz.t(), ur.t(), un.t())
        return (h_seq @ wo.t()) * S_WO + self.bo


def calib_normalizer_params(counts_176: np.ndarray):
    mu_f = counts_176.mean(axis=0)
    mad_f = np.abs(counts_176 - mu_f).mean(axis=0)
    init_mu = np.round(mu_f * 65536.0).astype(np.int32)
    init_mad = np.maximum(MAD_FLOOR_Q16, np.round(mad_f * 65536.0).astype(np.int32))
    alive0 = np.zeros(C_CH, dtype=np.uint8)
    alive0[:96] = (counts_176[:, :96].sum(axis=0) > 0).astype(np.uint8)
    was_active0 = np.zeros(C_CH, dtype=np.uint8)
    was_active0[:96] = ((counts_176[:, :96] > 0).mean(axis=0) >= 0.05).astype(np.uint8)
    return init_mu, init_mad, alive0, was_active0


def sim_self_healing_norm_float_approx(counts_176, init_mu, init_mad, alive0):
    mu = init_mu.astype(np.float32) / 65536.0
    mad = np.maximum(init_mad.astype(np.float32) / 65536.0, 16.0 / 256.0)
    x = np.clip((counts_176.astype(np.float32) - mu) / mad, -4.0, 4.0)
    x[:, alive0 == 0] = 0.0
    return x


def pack_ternary_matrix(mat: np.ndarray) -> bytes:
    rows, cols = mat.shape
    out = bytearray(rows * (cols // 4))
    idx = 0
    for r in range(rows):
        row = mat[r]
        for b in range(0, cols, 4):
            byte = 0
            for l in range(4):
                v = int(row[b + l])
                code = 1 if v > 0 else (2 if v < 0 else 0)
                byte |= code << (l * 2)
            out[idx] = byte
            idx += 1
    return bytes(out)


def per_dof_r2(truth_4: np.ndarray, pred_4: np.ndarray) -> list[float]:
    res = []
    for j in range(4):
        v = float(np.sum((truth_4[:, j] - truth_4[:, j].mean()) ** 2))
        e = float(np.sum((truth_4[:, j] - pred_4[:, j]) ** 2))
        res.append(round(1.0 - e / v, 4) if v > 0 else 0.0)
    return res


def main() -> None:
    t0 = time.time()
    torch.manual_seed(20261227)
    np.random.seed(20261227)
    torch.set_num_threads(4)

    base = Path(__file__).resolve().parent
    data_dir = base / "data"
    lock_dir = base / "locked_model"
    lock_dir.mkdir(parents=True, exist_ok=True)

    cal_sessions = pb.load_sessions(data_dir, splits=("calib",), unseal_blind_targets=False)
    val_sessions = pb.load_sessions(data_dir, splits=("dev-val",), unseal_blind_targets=False)

    all_cal_y4 = np.concatenate([s.targets_7[:, :4] for s in cal_sessions], axis=0)
    y_mean4 = all_cal_y4.mean(axis=0).astype(np.float64)
    y_std4 = all_cal_y4.std(axis=0).astype(np.float64)

    all_cal_counts = np.concatenate([s.counts_176 for s in cal_sessions], axis=0)
    day0_mu, day0_mad, day0_alive, day0_was_act = calib_normalizer_params(all_cal_counts)

    train_seqs = []
    for s in cal_sessions:
        imu, imad, alv, _ = calib_normalizer_params(s.counts_176)
        x_f = sim_self_healing_norm_float_approx(s.counts_176, imu, imad, alv)
        y_norm7 = np.zeros((len(x_f), OUT_D), dtype=np.float32)
        y_norm7[:, :4] = ((s.targets_7[:, :4] - y_mean4) / y_std4).astype(np.float32)
        train_seqs.append((x_f, y_norm7))

    model = HardwareMatchedTernaryGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    steps = 650
    batch_size = 48
    window = 100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(20261227)

    print(f"Training 1.58-bit Ternary QAT GRU on 6 calib sessions ({sum(len(x) for x,_ in train_seqs)} bins)...", flush=True)
    for step in range(1, steps + 1):
        xs, ys = [], []
        for _ in range(batch_size):
            x_s, y_s = train_seqs[int(rng.integers(len(train_seqs)))]
            st = int(rng.integers(0, len(x_s) - window))
            xs.append(x_s[st : st + window])
            ys.append(y_s[st : st + window])
        xb = torch.from_numpy(np.stack(xs))
        yb = torch.from_numpy(np.stack(ys))
        pred = model(xb)
        loss_active = ((pred[:, 25:, :4] - yb[:, 25:, :4]) ** 2).mean()
        loss_idle = 0.05 * (pred[:, 25:, 4:] ** 2).mean()
        loss = loss_active + loss_idle
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 150 == 0 or step == 1 or step == steps:
            print(f"  step {step:4d}/{steps} | active_4dof_mse={loss_active.item():.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()
    val_t_all, val_p_all = [], []
    with torch.no_grad():
        for s in val_sessions:
            imu, imad, alv, _ = calib_normalizer_params(s.counts_176[:500])
            x_warm = sim_self_healing_norm_float_approx(s.counts_176[500 - N_CAL_WARMUP : 500], imu, imad, alv)
            x_ev = sim_self_healing_norm_float_approx(s.counts_176[500:], imu, imad, alv)
            x_cat = np.concatenate([x_warm, x_ev], axis=0)
            p7 = model(torch.from_numpy(x_cat).unsqueeze(0)).squeeze(0).numpy()[N_CAL_WARMUP:]
            p4_phys = p7[:, :4] * y_std4 + y_mean4
            t4_phys = s.targets_7[500:, :4]
            dof_r2 = per_dof_r2(t4_phys, p4_phys)
            print(f"  dev-val {s.session_date}: per-DoF R^2={dof_r2} | mean_4dof_R^2={np.mean(dof_r2):.4f}", flush=True)
            val_t_all.append(t4_phys)
            val_p_all.append(p4_phys)

    vt = np.concatenate(val_t_all, axis=0)
    vp = np.concatenate(val_p_all, axis=0)
    dev_dof_r2 = per_dof_r2(vt, vp)
    dev_mean_r2 = float(np.mean(dev_dof_r2))
    print(f"Pre-unseal dev-val pooled per-DoF R^2: {dev_dof_r2} (mean={dev_mean_r2:.4f})", flush=True)

    with torch.no_grad():
        mats = [w.detach().cpu().numpy().astype(np.int8) for w in model.ternary_weights()]
        for m in mats[:3]:
            m[:, 96:] = 0
        bz = np.clip(np.round(model.bz.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        br = np.clip(np.round(model.br.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        bn = np.clip(np.round(model.bn.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        bo = np.clip(np.round(model.bo.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)

    rom_bytes = b"".join(pack_ternary_matrix(m) for m in mats)
    assert len(rom_bytes) == 29408
    (lock_dir / "weight_rom.bin").write_bytes(rom_bytes)
    np.savez(lock_dir / "biases_q12.npz", bz=bz, br=br, bn=bn, bo=bo)

    lock_meta = {
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rom_sha256": hashlib.sha256(rom_bytes).hexdigest(),
        "dev_val_per_dof_r2": dev_dof_r2,
        "dev_val_mean_4dof_r2": round(dev_mean_r2, 4),
        "y_mean_4dof": [float(x) for x in y_mean4],
        "y_std_4dof": [float(x) for x in y_std4],
        "day0_mu_q16": [int(x) for x in day0_mu],
        "day0_mad_q16": [int(x) for x in day0_mad],
        "day0_alive0": [int(x) for x in day0_alive],
        "day0_was_active0": [int(x) for x in day0_was_act],
    }
    (lock_dir / "PRE_UNSEAL_WEIGHT_LOCK.json").write_text(json.dumps(lock_meta, indent=2) + "\n")
    print(f"LOCKED weight_rom.bin (sha256={lock_meta['rom_sha256'][:16]}...)", flush=True)


if __name__ == "__main__":
    main()
