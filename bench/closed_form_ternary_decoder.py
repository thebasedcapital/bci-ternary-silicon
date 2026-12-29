#!/usr/bin/env python3
"""
closed_form_ternary_decoder.py
Single-Pass Closed-Form Subspace-Centered & Inverse-Hessian Ternary Readout Calibrator
for `bci_ternary_core.v` (v1) and `bci_ternary_core_v2.v` (Sky130HD: 0 $mul, 0 $div).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import struct
import time
import numpy as np

H_DIM_HW = 128
OUT_D_HW = 7
S_WO_HW = 2942
S_WX_DEF = (2669, 3225, 2301)
S_UH_DEF = (3518, 3852, 3123)
WO_ROM_OFFSET = 29184
WO_ROM_BYTES = 224
ROM_TOTAL_BYTES = 29408
SCALE_HW_Q12 = S_WO_HW / (32.0 * 8192.0)


@dataclass(frozen=True)
class TernaryReadoutPatch:
    wo_ternary_7x128: np.ndarray
    bo_q12_7: np.ndarray
    s_wo_7: np.ndarray
    wo_packed_224b: bytes
    ota_words_66x32: np.ndarray
    ota_crc16_ccitt: int
    degenerate_units_pruned: int
    changed_weights_vs_w0: int
    solve_time_ms: float


def unpack_ternary_rows(buf: np.ndarray | bytes, rows: int, cols: int) -> np.ndarray:
    raw = np.frombuffer(buf, dtype=np.uint8)
    w = np.zeros((rows, cols), dtype=np.int8)
    row_bytes = cols // 4
    for b_lane in range(4):
        codes = (raw.reshape(rows, row_bytes) >> (2 * b_lane)) & 3
        lane_w = np.where(codes == 1, 1, np.where(codes == 2, -1, 0)).astype(np.int8)
        w[:, b_lane::4] = lane_w
    return w


def pack_ternary_rows(w: np.ndarray) -> np.ndarray:
    rows, cols = w.shape
    assert cols % 4 == 0
    codes = np.where(w == 1, 1, np.where(w == -1, 2, 0)).astype(np.uint8)
    packed = (
        codes[:, 0::4]
        | (codes[:, 1::4] << 2)
        | (codes[:, 2::4] << 4)
        | (codes[:, 3::4] << 6)
    )
    return packed.reshape(-1).astype(np.uint8)


def crc16_ccitt_words32(words_u32: np.ndarray) -> int:
    crc = 0xFFFF
    for w in np.asarray(words_u32, dtype=np.uint32).reshape(-1):
        val = int(w)
        for bit in range(31, -1, -1):
            msb = (crc >> 15) & 1
            din = (val >> bit) & 1
            crc = ((crc << 1) & 0xFFFF) ^ (0x1021 if (msb ^ din) else 0)
    return crc


def build_ota_overlay_words(
    wo_packed_224b: bytes,
    bo_q12_7: np.ndarray,
    s_wo_7: np.ndarray | None = None,
    s_wx_3: tuple[int, int, int] = S_WX_DEF,
    s_uh_3: tuple[int, int, int] = S_UH_DEF,
) -> tuple[np.ndarray, int]:
    words = np.zeros(66, dtype=np.uint32)
    words[:56] = np.frombuffer(wo_packed_224b, dtype="<u4")
    s_wo = np.full(OUT_D_HW, S_WO_HW, dtype=np.uint16) if s_wo_7 is None else np.asarray(s_wo_7, dtype=np.uint16)
    bo_u16 = np.asarray(bo_q12_7, dtype=np.int16).view(np.uint16)
    for j in range(OUT_D_HW):
        words[56 + j] = (np.uint32(s_wo[j]) << np.uint32(16)) | np.uint32(bo_u16[j])
    words[63] = (np.uint32(s_wx_3[1] & 0xFFFF) << np.uint32(16)) | np.uint32(s_wx_3[0] & 0xFFFF)
    words[64] = (np.uint32(s_uh_3[0] & 0xFFFF) << np.uint32(16)) | np.uint32(s_wx_3[2] & 0xFFFF)
    words[65] = (np.uint32(s_uh_3[2] & 0xFFFF) << np.uint32(16)) | np.uint32(s_uh_3[1] & 0xFFFF)
    return words, crc16_ccitt_words32(words)


def filter_degenerate_input_channels(counts_u8: np.ndarray, n_raw_ch: int = 96, eps: float = 0.0) -> np.ndarray:
    alive0 = np.zeros(counts_u8.shape[1], dtype=np.uint8)
    x = counts_u8[:, :n_raw_ch].astype(np.float64)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    disp = np.linalg.norm(x_centered, axis=0)
    alive0[:n_raw_ch] = (disp > eps).astype(np.uint8)
    return alive0


def hw_readout_q12(
    h_q15: np.ndarray,
    wo_ternary: np.ndarray,
    bo_q12: np.ndarray,
    s_wo: int | np.ndarray = S_WO_HW,
    round_nearest: bool = True,
) -> np.ndarray:
    d_out = wo_ternary.shape[0]
    s_arr = np.broadcast_to(np.asarray(s_wo, dtype=np.int64), (d_out,))
    acc = (h_q15.astype(np.int32) @ wo_ternary.astype(np.int32).T).astype(np.int64)
    if round_nearest:
        shifted = np.right_shift(acc + 16, 5)
        scaled = np.right_shift(shifted * s_arr + 4096, 13)
    else:
        shifted = np.right_shift(acc, 5)
        scaled = np.right_shift(shifted * s_arr, 13)
    return (scaled + bo_q12[:d_out].astype(np.int64)).astype(np.int32)


def solve_closed_form_ternary_readout(
    h_q15: np.ndarray,
    y_target_q12: np.ndarray,
    w0_ternary: np.ndarray | None = None,
    lam: float = 1.0,
    deg_tol: float = 1e-3,
    round_nearest: bool = True,
    per_dof_scale: bool = False,
    h_unlabeled: np.ndarray | None = None,
    pool_weight: float = 1.0,
) -> TernaryReadoutPatch:
    t0 = time.perf_counter()
    if h_q15.ndim != 2 or h_q15.shape[1] != H_DIM_HW:
        raise ValueError(f"Expected h_q15 shape (T, 128), got {h_q15.shape}")
    d_act = y_target_q12.shape[1]
    if not (1 <= d_act <= OUT_D_HW):
        raise ValueError(f"Expected 1..7 target DoFs, got {d_act}")

    phi = h_q15.astype(np.float64) * SCALE_HW_Q12
    y_q12 = y_target_q12.astype(np.float64)

    phi_mean = np.mean(phi, axis=0, keepdims=True)
    y_mean = np.mean(y_q12, axis=0, keepdims=True)
    phi_c = phi - phi_mean
    y_c = y_q12 - y_mean

    gram = phi_c.T @ phi_c
    rhs = phi_c.T @ y_c

    if h_unlabeled is not None and h_unlabeled.shape[0] > 0:
        phi_u = h_unlabeled.astype(np.float64) * SCALE_HW_Q12
        phi_u_c = phi_u - np.mean(phi_u, axis=0, keepdims=True)
        n_lab, n_u = float(h_q15.shape[0]), float(phi_u.shape[0])
        cov_lab = gram / max(n_lab, 1.0)
        cov_u = (phi_u_c.T @ phi_u_c) / max(n_u, 1.0)
        w_u = (pool_weight * n_u) / (pool_weight * n_u + n_lab)
        gram = ((1.0 - w_u) * cov_lab + w_u * cov_u) * n_lab

    disp2 = np.diag(gram).copy()
    active = disp2 > (deg_tol * max(float(np.max(disp2)), 1e-12))

    lam_eff = lam * (np.trace(gram) / float(H_DIM_HW) + 1e-9)
    hess = gram + lam_eff * np.eye(H_DIM_HW)

    if w0_ternary is not None:
        w0_act = w0_ternary[:d_act].astype(np.float64)
        if per_dof_scale:
            phi_w0 = phi_c @ w0_act.T
            gamma0 = np.sum(phi_w0 * y_c, axis=0) / np.maximum(np.sum(phi_w0 ** 2, axis=0), 1e-9)
            gamma0 = np.clip(gamma0, 0.05, 20.0)
            w0_prior = w0_act * gamma0[:, None]
        else:
            w0_prior = w0_act
        grad_w0 = (gram @ w0_prior.T) - rhs
        w_cont = w0_prior - np.linalg.solve(hess, grad_w0).T
        rhs_eff = rhs + lam_eff * w0_prior.T
    else:
        w0_act = np.zeros((d_act, H_DIM_HW), dtype=np.float64)
        w_cont = np.linalg.solve(hess, rhs).T
        rhs_eff = rhs

    row_pre_scale = np.ones(d_act, dtype=np.float64)
    if per_dof_scale:
        for j in range(d_act):
            rms_w = float(np.sqrt(np.mean(w_cont[j, active] ** 2))) if np.any(active) else 1.0
            row_pre_scale[j] = max(rms_w * 1.5, 1e-3)
    w_scaled = w_cont / row_pre_scale[:, None]
    rhs_scaled = rhs_eff / row_pre_scale[None, :]

    perm = np.argsort(-disp2)
    inv_perm = np.argsort(perm)
    hess_p = hess[np.ix_(perm, perm)]
    w_p = w_scaled[:, perm].copy()
    act_p = active[perm]

    chol_inv = np.linalg.cholesky(np.linalg.inv(hess_p))
    q_p = np.zeros((d_act, H_DIM_HW), dtype=np.int8)
    for k in range(H_DIM_HW):
        qk = np.zeros(d_act) if not act_p[k] else np.clip(np.round(w_p[:, k]), -1.0, 1.0)
        q_p[:, k] = qk.astype(np.int8)
        err = (w_p[:, k] - qk) / chol_inv[k, k]
        if k + 1 < H_DIM_HW:
            w_p[:, k + 1 :] -= np.outer(err, chol_inv[k + 1 :, k])
    w_act = q_p[:, inv_perm]

    qf = w_act.astype(np.float64)
    grad = qf @ hess - rhs_scaled.T
    diag_h = np.diag(hess)
    for idx in perm:
        if not active[idx]:
            continue
        w_star_i = qf[:, idx] - grad[:, idx] / diag_h[idx]
        q_new = np.clip(np.round(w_star_i), -1.0, 1.0)
        dq = q_new - qf[:, idx]
        if np.any(dq != 0):
            qf[:, idx] = q_new
            grad += np.outer(dq, hess[idx, :])
    w_act = qf.astype(np.int8)

    s_wo_full = np.full(OUT_D_HW, S_WO_HW, dtype=np.uint16)
    if per_dof_scale:
        z_c = (h_q15.astype(np.float64) - np.mean(h_q15.astype(np.float64), axis=0, keepdims=True)) / 32.0
        lam_1d = (lam / float(H_DIM_HW)) * (float(np.sum(z_c ** 2)) / float(H_DIM_HW) + 1e-9)
        alpha_0 = S_WO_HW / 8192.0
        for j in range(d_act):
            qj = w_act[j].astype(np.float64)
            q_norm2 = float(np.dot(qj, qj))
            if q_norm2 < 1.0:
                s_wo_full[j] = S_WO_HW
                continue
            zq = z_c @ qj
            num = float(np.dot(zq, y_c[:, j])) + lam_1d * alpha_0 * float(np.dot(qj, w0_act[j]))
            den = float(np.dot(zq, zq)) + lam_1d * q_norm2
            alpha_star = max(1.0 / 8192.0, num / max(den, 1e-12))
            s_wo_full[j] = np.uint16(np.clip(np.round(alpha_star * 8192.0), 1, 65535))

    wo_full = np.zeros((OUT_D_HW, H_DIM_HW), dtype=np.int8)
    bo_full = np.zeros(OUT_D_HW, dtype=np.int16)
    wo_full[:d_act] = w_act

    hw_zero_bias = hw_readout_q12(
        h_q15, w_act, np.zeros(d_act, dtype=np.int16), s_wo=s_wo_full[:d_act], round_nearest=round_nearest
    ).astype(np.float64)
    bo_act = np.clip(np.round(np.mean(y_q12 - hw_zero_bias, axis=0)), -32768, 32767).astype(np.int16)
    bo_full[:d_act] = bo_act

    packed_bytes = pack_ternary_rows(wo_full).tobytes()
    ota_words, ota_crc = build_ota_overlay_words(packed_bytes, bo_full, s_wo_7=s_wo_full)
    changed = int(np.sum(w_act != w0_act.astype(np.int8)))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return TernaryReadoutPatch(
        wo_ternary_7x128=wo_full,
        bo_q12_7=bo_full,
        s_wo_7=s_wo_full,
        wo_packed_224b=packed_bytes,
        ota_words_66x32=ota_words,
        ota_crc16_ccitt=ota_crc,
        degenerate_units_pruned=int(np.sum(~active)),
        changed_weights_vs_w0=changed,
        solve_time_ms=dt_ms,
    )


def apply_patch_to_rom_and_rs(
    base_rom_bytes: bytes | np.ndarray,
    base_rs_text: str,
    patch: TernaryReadoutPatch,
) -> tuple[bytes, str]:
    rom_arr = np.frombuffer(base_rom_bytes, dtype=np.uint8).copy()
    if rom_arr.size != ROM_TOTAL_BYTES:
        raise ValueError(f"Expected {ROM_TOTAL_BYTES}-byte ROM, got {rom_arr.size}")
    rom_arr[WO_ROM_OFFSET : WO_ROM_OFFSET + WO_ROM_BYTES] = np.frombuffer(patch.wo_packed_224b, dtype=np.uint8)
    bo_vals = ", ".join(str(int(v)) for v in patch.bo_q12_7)
    updated_rs = re.sub(
        r"(BO_Q12\s*:\s*\[i16;\s*7\]\s*=\s*\[)[^\]]*(\];)",
        rf"\g<1>{bo_vals}\g<2>",
        base_rs_text,
    )
    return rom_arr.tobytes(), updated_rs
