#!/usr/bin/env python3
"""
Preregistered Blind-Test Dataset Downloader, SHA-256 Verifier & Hardware-Sealed Loader
Dataset: DANDI:001201 (v0.261026.1912) — LINK: Long-Term Intracortical Neural Activity and Kinematics
Origin:  University of Michigan (Chestek Lab), DOI: 10.48324/dandi.001201/0.261026.1912
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

C_CH_HW = 176
C_CH_RAW = 96
OUT_D_HW = 7
UA = "CorticalSiliconBench-BlindEval/1.0"

MANIFEST: dict = json.loads(r"""{
  "schema_version": 1,
  "dandiset_id": "001201",
  "dandiset_version": "0.261026.1912",
  "doi": "10.48324/dandi.001201/0.261026.1912",
  "title": "LINK: Long-Term Intracortical Neural Activity and Kinematics",
  "institution": "University of Michigan (Chestek Lab)",
  "subject": "sub-Monkey-N",
  "hardware_mapping": {
    "target_rtl": "bci_ternary_core_v2.v",
    "bin_size_seconds": 0.02,
    "input_feature": "analysis/ThresholdCrossings/data",
    "kinematic_outputs_4dof": [
      "analysis/index_position/data",
      "analysis/mrs_position/data",
      "analysis/index_velocity/data",
      "analysis/mrs_velocity/data"
    ],
    "unused_outputs_zeroed": [4, 5, 6]
  },
  "assets": [
    {"session_date": "20200708", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "fc9220d7-f3ad-40eb-9cc0-9e2ffd5bd016", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200708_ecephys.nwb", "size": 38287314, "sha256": "77e36c28afcce55cbd8f2c8761a9bb17556fc008041c11b7b8273613314d2839", "download_url": "https://api.dandiarchive.org/api/assets/fc9220d7-f3ad-40eb-9cc0-9e2ffd5bd016/download/"},
    {"session_date": "20200714", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "f6533dca-9bf3-4656-9718-dce7f1ed83ee", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200714_ecephys.nwb", "size": 40729090, "sha256": "62ae4e1dec6495243c9e1982220b77acf07cdbb9ad7805f0fc0e6a7694eb6a93", "download_url": "https://api.dandiarchive.org/api/assets/f6533dca-9bf3-4656-9718-dce7f1ed83ee/download/"},
    {"session_date": "20200729", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "35297831-1f0d-4fd1-8ddc-1f4a72b84579", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200729_ecephys.nwb", "size": 44421016, "sha256": "8d7f3d3d3629549720be06ef937409548b535304d3f3b5f0364e131a7ab1b7be", "download_url": "https://api.dandiarchive.org/api/assets/35297831-1f0d-4fd1-8ddc-1f4a72b84579/download/"},
    {"session_date": "20200731", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "74f7c2bd-1182-4332-affd-4c98d7db0318", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200731_ecephys.nwb", "size": 43709976, "sha256": "92a69b987de1af86a9bbc5fbbe7393c68c87f158464e578e5fdc9c488a08f3f9", "download_url": "https://api.dandiarchive.org/api/assets/74f7c2bd-1182-4332-affd-4c98d7db0318/download/"},
    {"session_date": "20200808", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "65e6c3d4-c2ad-453b-b87b-5dd1d41230fe", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200808_ecephys.nwb", "size": 46008562, "sha256": "3098813442001f74983683afe84c0c58d951b6ac8650d09fdd359ae5fac3b1e6", "download_url": "https://api.dandiarchive.org/api/assets/65e6c3d4-c2ad-453b-b87b-5dd1d41230fe/download/"},
    {"session_date": "20200811", "split": "calib", "horizon": "baseline_train", "sealed_targets": false, "asset_id": "68ac1ff9-b330-4bc2-9f9f-a7aa3a0427fd", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200811_ecephys.nwb", "size": 43935234, "sha256": "59033ab4ed9cdef93814e6c4d9f99062231882a7c0d96c213b1410e6837978eb", "download_url": "https://api.dandiarchive.org/api/assets/68ac1ff9-b330-4bc2-9f9f-a7aa3a0427fd/download/"},
    {"session_date": "20200904", "split": "dev-val", "horizon": "pre_blind_sanity", "sealed_targets": false, "asset_id": "06ad20a9-3af2-47f7-9852-9a09549f56bf", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200904_ecephys.nwb", "size": 46876354, "sha256": "a47de409d46d34edf34478106e955ab4816cb9ef741570d442e5ad271ca9f4b8", "download_url": "https://api.dandiarchive.org/api/assets/06ad20a9-3af2-47f7-9852-9a09549f56bf/download/"},
    {"session_date": "20200924", "split": "dev-val", "horizon": "pre_blind_sanity", "sealed_targets": false, "asset_id": "b9868d49-f641-4b95-a8e3-6295111b958b", "path": "sub-Monkey-N/sub-Monkey-N_ses-20200924_ecephys.nwb", "size": 36913714, "sha256": "aafb0f44f01f92892c81dbcc3f6b7e2491e4c4790a5de93f81295e9baff20667", "download_url": "https://api.dandiarchive.org/api/assets/b9868d49-f641-4b95-a8e3-6295111b958b/download/"},
    {"session_date": "20201002", "split": "blind-eval", "horizon": "H1_plus_1.5mo", "sealed_targets": true, "asset_id": "ebc5a29c-0489-425b-9ab7-e01575c74182", "path": "sub-Monkey-N/sub-Monkey-N_ses-20201002_ecephys.nwb", "size": 39924322, "sha256": "608b8062f1ccd8e7685ca4d9661ca0312c45a153e3dd1e19ee222cb0e6e063da", "download_url": "https://api.dandiarchive.org/api/assets/ebc5a29c-0489-425b-9ab7-e01575c74182/download/"},
    {"session_date": "20201023", "split": "blind-eval", "horizon": "H1_plus_2.5mo", "sealed_targets": true, "asset_id": "f946e4fe-51cc-4bb1-ac24-8929d86bd6ba", "path": "sub-Monkey-N/sub-Monkey-N_ses-20201023_ecephys.nwb", "size": 35357506, "sha256": "381c7e07032e37f3203096aeb77ac64acca1f6c425ebc1a482f19338b6ee9ef4", "download_url": "https://api.dandiarchive.org/api/assets/f946e4fe-51cc-4bb1-ac24-8929d86bd6ba/download/"},
    {"session_date": "20201203", "split": "blind-eval", "horizon": "H2_plus_3.5mo", "sealed_targets": true, "asset_id": "1882701a-05fc-4d22-8cff-e507bcc95858", "path": "sub-Monkey-N/sub-Monkey-N_ses-20201203_ecephys.nwb", "size": 38444066, "sha256": "3cf64e181cbf1b96d7a819b82330a1d6444232c1e812ec35135f9ddd29285741", "download_url": "https://api.dandiarchive.org/api/assets/1882701a-05fc-4d22-8cff-e507bcc95858/download/"},
    {"session_date": "20201212", "split": "blind-eval", "horizon": "H2_plus_4.0mo", "sealed_targets": true, "asset_id": "27eec9e0-12ec-4867-8b60-648719ef6ff4", "path": "sub-Monkey-N/sub-Monkey-N_ses-20201212_ecephys.nwb", "size": 57293090, "sha256": "82286ca7e736620b90c382f17f0a4b84e07ed15984ff4585f8c1d01a0cc849bc", "download_url": "https://api.dandiarchive.org/api/assets/27eec9e0-12ec-4867-8b60-648719ef6ff4/download/"},
    {"session_date": "20210305", "split": "blind-eval", "horizon": "H3_plus_6.5mo", "sealed_targets": true, "asset_id": "a591beec-9511-47d1-9b51-e8e6de4aced4", "path": "sub-Monkey-N/sub-Monkey-N_ses-20210305_ecephys.nwb", "size": 45594866, "sha256": "a7c31bd9087ea9a2475e99840347bfa4944ba7ffd3fb9f833b6d0e3393b4ce02", "download_url": "https://api.dandiarchive.org/api/assets/a591beec-9511-47d1-9b51-e8e6de4aced4/download/"},
    {"session_date": "20210330", "split": "blind-eval", "horizon": "H3_plus_7.5mo", "sealed_targets": true, "asset_id": "9ca7899e-4a19-431a-8275-2d5960032e9e", "path": "sub-Monkey-N/sub-Monkey-N_ses-20210330_ecephys.nwb", "size": 40958562, "sha256": "49bab504605395fb46da4a57c1c9199848883d72682082585f67fbc0bcb8d312", "download_url": "https://api.dandiarchive.org/api/assets/9ca7899e-4a19-431a-8275-2d5960032e9e/download/"},
    {"session_date": "20210802", "split": "blind-eval", "horizon": "H4_plus_12.0mo", "sealed_targets": true, "asset_id": "8f8d7683-bfe2-417c-a92d-ae50418da659", "path": "sub-Monkey-N/sub-Monkey-N_ses-20210802_ecephys.nwb", "size": 42249746, "sha256": "768687c0b5dd3a3cdd60e6f8f88351323704b39eac9dafc26291431d17d8c47c", "download_url": "https://api.dandiarchive.org/api/assets/8f8d7683-bfe2-417c-a92d-ae50418da659/download/"},
    {"session_date": "20210831", "split": "blind-eval", "horizon": "H4_plus_12.5mo", "sealed_targets": true, "asset_id": "330df60f-41ac-4a7d-ad4f-1ecc0ae6793d", "path": "sub-Monkey-N/sub-Monkey-N_ses-20210831_ecephys.nwb", "size": 35751810, "sha256": "468485d69b57a3554273b596d1fc26bfff82b1c2ed2758ad5a1434d33142d9f8", "download_url": "https://api.dandiarchive.org/api/assets/330df60f-41ac-4a7d-ad4f-1ecc0ae6793d/download/"},
    {"session_date": "20220801", "split": "blind-eval", "horizon": "H5_plus_24.0mo", "sealed_targets": true, "asset_id": "4831b0a5-204f-4ecd-8b1c-7f8038054c4d", "path": "sub-Monkey-N/sub-Monkey-N_ses-20220801_ecephys.nwb", "size": 35124802, "sha256": "cfacdbe3f33540e9b7d39a7eba2605448a365dffa038a81c61f8e1cd133591f2", "download_url": "https://api.dandiarchive.org/api/assets/4831b0a5-204f-4ecd-8b1c-7f8038054c4d/download/"},
    {"session_date": "20220831", "split": "blind-eval", "horizon": "H5_plus_24.5mo", "sealed_targets": true, "asset_id": "2bdb6722-8229-4c92-871a-e1062ec95160", "path": "sub-Monkey-N/sub-Monkey-N_ses-20220831_ecephys.nwb", "size": 40834130, "sha256": "c194b6df81f669cdd9cb77279d84cebb38122c7aa71d79503946ad040c717c11", "download_url": "https://api.dandiarchive.org/api/assets/2bdb6722-8229-4c92-871a-e1062ec95160/download/"},
    {"session_date": "20230606", "split": "blind-eval", "horizon": "H6_plus_34.0mo", "sealed_targets": true, "asset_id": "cfc4bacf-8e4c-469e-938f-87e973c867da", "path": "sub-Monkey-N/sub-Monkey-N_ses-20230606_ecephys.nwb", "size": 41454040, "sha256": "312c190a54d5dedcef727a0297bca3a1b9b66133e0a2106eb84702ce1ed98c0b", "download_url": "https://api.dandiarchive.org/api/assets/cfc4bacf-8e4c-469e-938f-87e973c867da/download/"},
    {"session_date": "20230622", "split": "blind-eval", "horizon": "H6_plus_34.5mo", "sealed_targets": true, "asset_id": "6c90efe9-f100-4196-9b92-0e27e78aa13f", "path": "sub-Monkey-N/sub-Monkey-N_ses-20230622_ecephys.nwb", "size": 46628472, "sha256": "9f2108a3505d367c70e80858c9de37040aa8267ab6026a9eb21fa0b2d9f8fb1b", "download_url": "https://api.dandiarchive.org/api/assets/6c90efe9-f100-4196-9b92-0e27e78aa13f/download/"}
  ]
}""")


@dataclass(frozen=True)
class BlindSession:
    session_date: str
    split: str
    horizon: str
    counts_176: np.ndarray
    alive0_176: np.ndarray
    targets_7: np.ndarray | None
    timestamps: np.ndarray


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify(data_dir: Path, splits: tuple[str, ...] = ("calib", "dev-val", "blind-eval"), workers: int = 8) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
    selected = [a for a in MANIFEST["assets"] if a["split"] in splits]

    def fetch_one(asset: dict) -> Path:
        dest = data_dir / asset["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == asset["size"]:
            if sha256_file(dest) == asset["sha256"]:
                print(f"[OK]      {asset['split']:10s} {asset['session_date']} ({asset['size']/(1024*1024):.1f} MB) verified", flush=True)
                return dest
        tmp = dest.with_suffix(".nwb.part")
        req = urllib.request.Request(asset["download_url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while buf := resp.read(1024 * 1024):
                out.write(buf)
        got_sha = sha256_file(tmp)
        if got_sha != asset["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {asset['path']}: got {got_sha}, expected {asset['sha256']}")
        tmp.replace(dest)
        print(f"[FETCHED] {asset['split']:10s} {asset['session_date']} ({asset['size']/(1024*1024):.1f} MB) sha256={got_sha[:12]}...", flush=True)
        return dest

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fetch_one, selected))


def load_sessions(
    data_dir: Path,
    splits: tuple[str, ...] = ("calib", "dev-val"),
    unseal_blind_targets: bool = False,
) -> list[BlindSession]:
    import h5py

    if "blind-eval" in splits and unseal_blind_targets:
        audit_path = data_dir / "BLIND_UNSEAL_AUDIT.json"
        rec = {
            "unsealed_at_utc": datetime.now(timezone.utc).isoformat(),
            "dandiset": "DANDI:001201/0.261026.1912",
            "requested_splits": list(splits),
        }
        if not audit_path.exists():
            audit_path.write_text(json.dumps(rec, indent=2) + "\n")

    out: list[BlindSession] = []
    for asset in MANIFEST["assets"]:
        if asset["split"] not in splits:
            continue
        p = data_dir / asset["path"]
        if not p.exists():
            raise FileNotFoundError(f"Missing verified NWB file: {p}")
        with h5py.File(p, "r") as f:
            tc = f["analysis/ThresholdCrossings/data"][:]
            ts = f["analysis/ThresholdCrossings/timestamps"][:]
            T = tc.shape[0]
            assert tc.shape[1] == C_CH_RAW, f"Expected 96 channels, got {tc.shape[1]}"

            counts_176 = np.zeros((T, C_CH_HW), dtype=np.uint8)
            counts_176[:, :C_CH_RAW] = np.clip(np.round(tc), 0, 255).astype(np.uint8)

            alive0_176 = np.zeros(C_CH_HW, dtype=np.uint8)
            init_slice = counts_176[:500, :C_CH_RAW] if asset["split"] == "blind-eval" else counts_176[:, :C_CH_RAW]
            alive0_176[:C_CH_RAW] = (init_slice.sum(axis=0) > 0).astype(np.uint8)

            if asset["split"] == "blind-eval" and not unseal_blind_targets:
                targets_7 = None
            else:
                targets_7 = np.zeros((T, OUT_D_HW), dtype=np.float32)
                targets_7[:, 0] = f["analysis/index_position/data"][:, 0]
                targets_7[:, 1] = f["analysis/mrs_position/data"][:, 0]
                targets_7[:, 2] = f["analysis/index_velocity/data"][:, 0]
                targets_7[:, 3] = f["analysis/mrs_velocity/data"][:, 0]

        out.append(
            BlindSession(
                session_date=asset["session_date"],
                split=asset["split"],
                horizon=asset["horizon"],
                counts_176=counts_176,
                alive0_176=alive0_176,
                targets_7=targets_7,
                timestamps=ts,
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "blind_dandi001201" / "data")
    ap.add_argument("--splits", nargs="+", default=["calib", "dev-val", "blind-eval"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    paths = download_and_verify(args.data_dir, tuple(args.splits), workers=args.workers)
    tot_mb = sum(p.stat().st_size for p in paths) / (1024 * 1024)
    print(f"\nREADY: {len(paths)} SHA-256-verified NWB sessions ({tot_mb:.1f} MB) in {args.data_dir}")


if __name__ == "__main__":
    main()
