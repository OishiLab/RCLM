"""RCLM inference CLI.

Predict a future skull-stripped MNI T1 from a baseline image with optional
ROI volume-change-ratio (VCR) conditioning.
"""

from __future__ import annotations

import argparse
import glob
import os
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm as std_tqdm

tqdm = partial(std_tqdm, dynamic_ncols=True)

from utils.condition import (
    build_condition,
    parse_sex,
    resolve_roi_change_rates,
    roi_columns,
)
from utils.image import (
    model_grid,
    normalize_image,
    output_grid,
    resample_displacement,
    save_nifti,
)
from utils.load_model import dump_run_metadata, load_models, resolve_device
from utils.morph import folding_stats, warp


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RCLM inference: warp a baseline T1 toward a future timepoint."
    )
    parser.add_argument(
        "-i",
        required=True,
        help="Input folder (or a single .nii/.nii.gz file) with skull-stripped MNI T1 image(s).",
    )
    parser.add_argument(
        "-o",
        required=True,
        help="Output folder (created if missing).",
    )
    parser.add_argument(
        "-m",
        required=True,
        help="Model folder containing rclm.pth and args.json.",
    )
    parser.add_argument(
        "--sex",
        required=True,
        help="Subject sex: F/M or 0/1 (required).",
    )
    parser.add_argument(
        "--age",
        type=float,
        required=True,
        help="Baseline age in years (required).",
    )
    parser.add_argument(
        "--years",
        type=float,
        required=True,
        help="Elapsed years from baseline to the simulated target (required).",
    )
    parser.add_argument(
        "--vcr-lateral-ventricle",
        type=float,
        default=None,
        dest="vcr_lv",
        help="Total relative VCR for LateralVentricle (ICV-normalized).",
    )
    parser.add_argument(
        "--vcr-amyg",
        type=float,
        default=None,
        dest="vcr_amyg",
        help="Total relative VCR for Amyg (ICV-normalized).",
    )
    parser.add_argument(
        "--vcr-hippo",
        type=float,
        default=None,
        dest="vcr_hippo",
        help="Total relative VCR for Hippo (ICV-normalized).",
    )
    parser.add_argument(
        "--vcr-sylvian",
        type=float,
        default=None,
        dest="vcr_sylvian",
        help="Total relative VCR for SylvianFissureExt (ICV-normalized).",
    )
    parser.add_argument(
        "--no-roi-change",
        action="store_true",
        help="Disable VCR conditioning (RCLM w/o VCR). Overrides --vcr-*.",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help=(
            "Before RCLM, register each input to template/MNI_FULL.nii.gz with ANTsPy TRSAA "
            "and write *_MNI_trsaa.nii.gz under the output folder."
        ),
    )
    parser.add_argument(
        "--mni",
        default=None,
        help="Optional MNI template path for --register (default: template/MNI_FULL.nii.gz).",
    )
    parser.add_argument(
        "--output-voxel-size",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Output voxel size in mm (default: 1 1 1).",
    )
    parser.add_argument(
        "--save-disp",
        action="store_true",
        help="Also save the displacement field as *_disp.npy.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (cuda / mps / cpu). Default: auto.",
    )
    return parser


def collect_inputs(path: str) -> list[Path]:
    p = Path(path)
    if p.is_file():
        if not (str(p).endswith(".nii") or str(p).endswith(".nii.gz")):
            raise ValueError(f"Input file must be NIfTI: {p}")
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Input path not found: {p}")
    files = sorted(glob.glob(os.path.join(str(p), "**", "*.nii"), recursive=True))
    files += sorted(glob.glob(os.path.join(str(p), "**", "*.nii.gz"), recursive=True))
    # Avoid double-counting foo.nii when foo.nii.gz also matches poorly; keep unique
    uniq = sorted({Path(f).resolve() for f in files})
    if not uniq:
        raise FileNotFoundError(f"No NIfTI files found under {p}")
    return uniq


def build_vcr_by_roi(args: argparse.Namespace) -> dict[str, float] | None:
    mapping = {
        "LateralVentricle": args.vcr_lv,
        "Amyg": args.vcr_amyg,
        "Hippo": args.vcr_hippo,
        "SylvianFissureExt": args.vcr_sylvian,
    }
    if all(v is None for v in mapping.values()):
        return None
    # Keep Nones out so resolve_roi_change_rates can detect missing ROIs.
    return {k: float(v) for k, v in mapping.items() if v is not None}


@torch.inference_mode()
def predict_one(
    image_path: Path,
    *,
    image_model,
    condition_embedder,
    vecint,
    saved_args: dict,
    device: torch.device,
    condition: np.ndarray,
    output_voxel_size: tuple[float, float, float],
) -> tuple[np.ndarray, nib.Nifti1Image, np.ndarray, dict]:
    image_size = tuple(int(x) for x in saved_args["image_size"])
    voxel_size = tuple(float(x) for x in saved_args["voxel_size"])

    source = model_grid(image_path, image_size, voxel_size)
    src_model = normalize_image(source.get_fdata(dtype=np.float32))
    src_model_t = torch.from_numpy(src_model[None, None]).to(device=device, dtype=torch.float32)

    reference = output_grid(image_path, output_voxel_size)
    out_norm = normalize_image(reference.get_fdata(dtype=np.float32))
    out_t = torch.from_numpy(out_norm[None, None]).to(device=device, dtype=torch.float32)

    cond_t = torch.from_numpy(condition[None]).to(device=device, dtype=torch.float32)
    z = condition_embedder(cond_t)
    velocity = image_model(src_model_t, z)
    disp = vecint(velocity)
    disp_out = resample_displacement(disp[0].cpu().numpy(), source.affine, reference)
    disp_out_t = torch.from_numpy(disp_out[None]).to(device)
    warped = warp(out_t, disp_out_t, mode="bilinear")
    jacobian = {"model_grid": folding_stats(disp), "output_grid": folding_stats(disp_out_t)}
    return warped[0, 0].cpu().numpy(), reference, disp_out[None], jacobian


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Device: {device}")

    image_model, condition_embedder, vecint, saved_args, model_meta = load_models(
        Path(args.m), device
    )
    columns = roi_columns(saved_args)
    sex = parse_sex(args.sex)
    output_voxel_size = tuple(
        float(x) for x in (args.output_voxel_size if args.output_voxel_size else (1.0, 1.0, 1.0))
    )

    rates, use_roi_change, vcr_mode = resolve_roi_change_rates(
        columns=columns,
        vcr_by_roi=build_vcr_by_roi(args),
        force_disable=bool(args.no_roi_change),
    )
    condition = build_condition(
        sex=sex,
        age=float(args.age),
        years=float(args.years),
        saved_args=saved_args,
        roi_change_rates=rates,
        use_roi_change=use_roi_change,
    )

    print(f"Condition mode: {vcr_mode}")
    print(f"ROI columns: {columns}")
    print(f"ROI change rates: {rates.tolist()}")
    print(f"Condition vector ({condition.size}): {np.round(condition, 4).tolist()}")

    out_root = Path(args.o)
    out_root.mkdir(parents=True, exist_ok=True)

    inputs = collect_inputs(args.i)
    print(f"Found {len(inputs)} image(s)")

    for image_path in tqdm(inputs, desc="RCLM"):
        reg_meta = None
        if args.register:
            from utils.register import mni_template_path, register_to_mni, registered_output_name

            mni_path = Path(args.mni) if args.mni else mni_template_path()
            reg_path = out_root / registered_output_name(image_path)
            print(f"Registering to MNI (TRSAA): {image_path.name} -> {reg_path.name}")
            reg_meta = register_to_mni(
                image_path,
                reg_path,
                mni_path=mni_path,
            )
            image_path = reg_path

        warped, reference, disp, jacobian = predict_one(
            image_path,
            image_model=image_model,
            condition_embedder=condition_embedder,
            vecint=vecint,
            saved_args=saved_args,
            device=device,
            condition=condition,
            output_voxel_size=output_voxel_size,
        )

        stem = image_path.name
        if stem.endswith(".nii.gz"):
            stem = stem[: -len(".nii.gz")]
        elif stem.endswith(".nii"):
            stem = stem[: -len(".nii")]

        years_tag = f"{float(args.years):g}y"
        mode_tag = "vcr" if use_roi_change else "novcr"
        out_name = f"{stem}_rclm_{years_tag}_{mode_tag}.nii.gz"
        out_path = out_root / out_name
        save_nifti(out_path, warped, reference)

        meta = {
            "input": str(image_path),
            "output": str(out_path),
            "sex": sex,
            "age": float(args.age),
            "years": float(args.years),
            "vcr_mode": vcr_mode,
            "use_roi_change": use_roi_change,
            "roi_columns": columns,
            "roi_change_rates": rates.tolist(),
            "condition": condition.tolist(),
            "output_voxel_size": list(output_voxel_size),
            "jacobian": jacobian,
            "registration": reg_meta,
            "model": model_meta,
        }
        dump_run_metadata(out_root / f"{stem}_rclm_{years_tag}_{mode_tag}.json", meta)

        if args.save_disp:
            np.save(out_root / f"{stem}_rclm_{years_tag}_{mode_tag}_disp.npy", disp)

        print(f"Saved: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
