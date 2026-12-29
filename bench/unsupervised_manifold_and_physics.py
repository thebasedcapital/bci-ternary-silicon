#!/usr/bin/env python3
"""
unsupervised_manifold_and_physics.py
Companion Breakthrough Modules for `bci_ternary_core_v2.v`
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from closed_form_ternary_decoder import (
    H_DIM_HW,
    OUT_D_HW,
    S_WO_HW,
    SCALE_HW_Q12,
    TernaryReadoutPatch,
    build_ota_overlay_words,
    hw_readout_q12,
    pack_ternary_rows,
)


@dataclass(frozen=True)
class Day0ManifoldAnchor:
    h_mean_q15: np.ndarray
    cov_day0: np.ndarray
    wo_day0_tern: np.ndarray
    bo_day0_q12: np.ndarray


def oas_shrinkage_cov(hc: np.ndarray) -> tuple[np.ndarray, float]:
    n, p = hc.shape
    s = (hc.T @ hc) / max(n - 1, 1)
    tr_s = float(np.trace(s))
    tr_s2 = float(np.sum(s * s))
    mu = tr_s / float(p)
    num = (1.0 - 2.0 / float(p)) * tr_s2 + tr_s * tr_s
    den = (float(n) + 1.0 - 2.0 / float(p)) * (tr_s2 - (tr_s * tr_s) / float(p))
    rho = 1.0 if den <= 1e-18 else float(np.clip(num / den, 0.0, 1.0))
    cov = (1.0 - rho) * s + rho * mu * np.eye(p)
    return cov, rho


def build_day0_manifold_anchor(
    h_day0_q15: np.ndarray,
    wo_day0_tern: np.ndarray,
    bo_day0_q12: np.ndarray,
) -> Day0ManifoldAnchor:
    h = h_day0_q15.astype(np.float64)
    mu = np.mean(h, axis=0)
    cov0, _ = oas_shrinkage_cov(h - mu)
    return Day0ManifoldAnchor(
        h_mean_q15=mu,
        cov_day0=cov0,
        wo_day0_tern=wo_day0_tern.copy(),
        bo_day0_q12=bo_day0_q12.copy(),
    )


def _bures_wasserstein_topk_map(
    cov0: np.ndarray,
    cov_t: np.ndarray,
    top_k: int = 24,
    shrink: float = 0.5,
) -> np.ndarray:
    p = cov0.shape[0]
    k = int(np.clip(top_k, 1, p))

    ev_t, u_t = np.linalg.eigh(cov_t)
    idx = np.argsort(-ev_t)[:k]
    u_k = u_t[:, idx]
    d_t = np.maximum(ev_t[idx], 1e-6 * max(float(np.mean(ev_t)), 1.0))

    c0_sub = u_k.T @ cov0 @ u_k
    c0_sub = 0.5 * (c0_sub + c0_sub.T)
    rt_half = np.sqrt(d_t)
    rt_inv_half = 1.0 / rt_half

    mid = (rt_half[:, None] * c0_sub) * rt_half[None, :]
    mid = 0.5 * (mid + mid.T)
    ev_m, u_m = np.linalg.eigh(mid)
    mid_half = (u_m * np.sqrt(np.maximum(ev_m, 0.0))) @ u_m.T
    t_sub = (rt_inv_half[:, None] * mid_half) * rt_inv_half[None, :]

    tr_ratio = float(np.trace(cov_t)) / max(float(np.trace(cov0)), 1e-9)
    tail_gain = min(1.0, float(np.sqrt(1.0 / max(tr_ratio, 1.0))))
    p_sub = u_k @ u_k.T
    t_full = (u_k @ t_sub @ u_k.T) + tail_gain * (np.eye(p) - p_sub)
    return (1.0 - shrink) * np.eye(p) + shrink * t_full


def align_unsupervised_ternary_readout(
    h_unlabeled_q15: np.ndarray,
    anchor: Day0ManifoldAnchor,
    d_active: int = 4,
    mode: str = "auto",
    top_k: int = 24,
    shrink: float = 0.5,
    lam_prior: float = 0.5,
    deg_tol: float = 1e-3,
    round_nearest: bool = True,
) -> TernaryReadoutPatch:
    t0 = time.perf_counter()
    h = h_unlabeled_q15.astype(np.float64)
    mu_t = np.mean(h, axis=0)
    cov_t, _ = oas_shrinkage_cov(h - mu_t)

    tr0 = max(float(np.trace(anchor.cov_day0)), 1e-9)
    trt = float(np.trace(cov_t))
    tr_ratio = trt / tr0

    use_diag = (mode == "diag") or (mode == "auto" and 0.67 <= tr_ratio <= 1.5)
    if use_diag:
        v0 = np.maximum(np.diag(anchor.cov_day0), 1e-6 * (tr0 / H_DIM_HW))
        vt = np.maximum(np.diag(cov_t), 1e-6 * max(trt / H_DIM_HW, 1.0))
        d_scale = (1.0 - shrink) + shrink * np.clip(np.sqrt(v0 / vt), 0.25, 4.0)
        a_mat = np.diag(d_scale)
    else:
        a_mat = _bures_wasserstein_topk_map(anchor.cov_day0, cov_t, top_k=top_k, shrink=shrink)

    w0_act = anchor.wo_day0_tern[:d_active].astype(np.float64)
    w_eff = w0_act @ a_mat

    disp2 = np.diag(cov_t).copy()
    active = disp2 > (deg_tol * max(float(np.max(disp2)), 1e-12))
    tr_mean = trt / float(H_DIM_HW) + 1e-9
    lam_eff = lam_prior * tr_mean
    h_metric = cov_t + (lam_eff + max(1e-4 * tr_mean, 1e-6)) * np.eye(H_DIM_HW)
    rhs_eff = (w_eff @ cov_t) + lam_eff * w0_act
    w_star = np.linalg.solve(h_metric, rhs_eff.T).T

    perm = np.argsort(-disp2)
    inv_perm = np.argsort(perm)
    h_p = h_metric[np.ix_(perm, perm)]
    w_p = w_star[:, perm].copy()
    act_p = active[perm]

    chol_inv = np.linalg.cholesky(np.linalg.inv(h_p))
    q_p = np.zeros((d_active, H_DIM_HW), dtype=np.int8)
    for k in range(H_DIM_HW):
        qk = np.zeros(d_active) if not act_p[k] else np.clip(np.round(w_p[:, k]), -1.0, 1.0)
        q_p[:, k] = qk.astype(np.int8)
        err = (w_p[:, k] - qk) / chol_inv[k, k]
        if k + 1 < H_DIM_HW:
            w_p[:, k + 1 :] -= np.outer(err, chol_inv[k + 1 :, k])
    w_act = q_p[:, inv_perm]

    qf = w_act.astype(np.float64)
    grad = qf @ h_metric - rhs_eff
    diag_h = np.diag(h_metric)
    for idx in perm:
        if not active[idx]:
            continue
        q_new = np.clip(np.round(qf[:, idx] - grad[:, idx] / diag_h[idx]), -1.0, 1.0)
        dq = q_new - qf[:, idx]
        if np.any(dq != 0):
            qf[:, idx] = q_new
            grad += np.outer(dq, h_metric[idx, :])
    w_act = qf.astype(np.int8)

    day0_mean_q12 = (anchor.h_mean_q15 @ w0_act.T) * SCALE_HW_Q12 + anchor.bo_day0_q12[:d_active].astype(np.float64)
    hw_zero_bias = hw_readout_q12(
        h_unlabeled_q15, w_act, np.zeros(d_active, dtype=np.int16), round_nearest=round_nearest
    ).astype(np.float64)
    bo_act = np.clip(np.round(day0_mean_q12 - np.mean(hw_zero_bias, axis=0)), -32768, 32767).astype(np.int16)

    wo_full = np.zeros((OUT_D_HW, H_DIM_HW), dtype=np.int8)
    bo_full = np.zeros(OUT_D_HW, dtype=np.int16)
    s_wo_full = np.full(OUT_D_HW, S_WO_HW, dtype=np.uint16)
    wo_full[:d_active] = w_act
    bo_full[:d_active] = bo_act

    packed_bytes = pack_ternary_rows(wo_full).tobytes()
    ota_words, ota_crc = build_ota_overlay_words(packed_bytes, bo_full, s_wo_7=s_wo_full)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return TernaryReadoutPatch(
        wo_ternary_7x128=wo_full,
        bo_q12_7=bo_full,
        s_wo_7=s_wo_full,
        wo_packed_224b=packed_bytes,
        ota_words_66x32=ota_words,
        ota_crc16_ccitt=ota_crc,
        degenerate_units_pruned=int(np.sum(~active)),
        changed_weights_vs_w0=int(np.sum(w_act != anchor.wo_day0_tern[:d_active])),
        solve_time_ms=dt_ms,
    )


def sr_sym_round(v: np.ndarray | int, k: int) -> np.ndarray:
    arr = np.asarray(v, dtype=np.int64)
    if k <= 0:
        return arr
    half = np.int64(1 << (k - 1))
    pos = np.right_shift(np.abs(arr) + half, k)
    return np.where(arr < 0, -pos, pos)


def shift_add_physics_fuse_q12(
    q12_pos: np.ndarray,
    q12_vel: np.ndarray,
    v_shift_1: int = 4,
    v_shift_2: int = 7,
    alpha_shift: int = 2,
    gv_shift: int = 2,
    beta_shift: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    p_in = np.asarray(q12_pos, dtype=np.int64)
    v_in = np.asarray(q12_vel, dtype=np.int64)
    if p_in.shape != v_in.shape or p_in.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes for q12_pos and q12_vel, got {p_in.shape} vs {v_in.shape}")

    t_len, n_dof = p_in.shape
    p_out = np.empty((t_len, n_dof), dtype=np.int32)
    v_out = np.empty((t_len, n_dof), dtype=np.int32)

    p_s = np.clip(p_in[0], -32768, 32767)
    v_s = np.clip(v_in[0], -32768, 32767)
    p_out[0] = p_s.astype(np.int32)
    v_out[0] = v_s.astype(np.int32)

    for t in range(1, t_len):
        dv = sr_sym_round(v_s, v_shift_1) + (sr_sym_round(v_s, v_shift_2) if v_shift_2 > 0 else 0)
        p_pred = p_s + dv
        ep = p_in[t] - p_pred
        ev = v_in[t] - v_s
        p_s = np.clip(p_pred + sr_sym_round(ep, alpha_shift), -32768, 32767)
        v_s = np.clip(v_s + sr_sym_round(ev, gv_shift) + sr_sym_round(ep, beta_shift), -32768, 32767)
        p_out[t] = p_s.astype(np.int32)
        v_out[t] = v_s.astype(np.int32)

    return p_out, v_out


def shift_add_ema_vel_q12(q12_vel: np.ndarray, alpha_shift: int = 2) -> np.ndarray:
    v_in = np.asarray(q12_vel, dtype=np.int64)
    out = np.empty_like(v_in, dtype=np.int32)
    v_s = np.clip(v_in[0], -32768, 32767)
    out[0] = v_s.astype(np.int32)
    for t in range(1, v_in.shape[0]):
        v_s = np.clip(v_s + sr_sym_round(v_in[t] - v_s, alpha_shift), -32768, 32767)
        out[t] = v_s.astype(np.int32)
    return out
