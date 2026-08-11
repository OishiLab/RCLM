"""CLI: register skull-stripped T1 to MNI with ANTsPy TRSAA."""

from __future__ import annotations

import argparse
import glob
import json
import os
from functools import partial
from pathlib import Path

from tqdm import tqdm as std_tqdm

tqdm = partial(std_tqdm, dynamic_ncols=True)

from utils.register import (
    DEFAULT_REG_ITERATIONS,
    mni_template_path,
    register_to_mni,
    registered_output_name,
)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Register skull-stripped T1 MRI to MNI_FULL with ANTsPy TRSAA "
            "(Translation → Rigid → Similarity → Affine → Affine)."
        )
    )
    parser.add_argument(
        "-i",
        required=True,
        help="Input folder or a single .nii/.nii.gz file.",
    )
    parser.add_argument(
        "-o",
        required=True,
        help="Output folder for registered NIfTI files.",
    )
    parser.add_argument(
        "-t",
        "--mni",
        default=None,
        dest="mni",
        help="MNI template NIfTI path (default: template/MNI_FULL.nii.gz).",
    )
    parser.add_argument(
        "--template-dir",
        default=None,
        help="Folder containing MNI_FULL.nii.gz (default: template/). Ignored if -t/--mni is set.",
    )
    parser.add_argument(
        "--reg-iterations",
        type=int,
        nargs=3,
        metavar=("A", "B", "C"),
        default=list(DEFAULT_REG_ITERATIONS),
        help=f"TRSAA reg_iterations (default: {' '.join(map(str, DEFAULT_REG_ITERATIONS))}).",
    )
    parser.add_argument(
        "--save-transforms",
        action="store_true",
        help="Also copy ANTs forward transforms next to the output image.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose ANTs registration logging.",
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
    uniq = sorted({Path(f).resolve() for f in files})
    if not uniq:
        raise FileNotFoundError(f"No NIfTI files found under {p}")
    return uniq


def main() -> None:
    args = create_parser().parse_args()
    out_root = Path(args.o)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mni:
        mni_path = Path(args.mni)
    else:
        mni_path = mni_template_path(args.template_dir)
    print(f"MNI template: {mni_path}")
    print(f"Transform: TRSAA  reg_iterations={tuple(args.reg_iterations)}")

    inputs = collect_inputs(args.i)
    print(f"Found {len(inputs)} image(s)")

    for moving in tqdm(inputs, desc="TRSAA"):
        out_path = out_root / registered_output_name(moving)
        result = register_to_mni(
            moving,
            out_path,
            mni_path=mni_path,
            reg_iterations=args.reg_iterations,
            verbose=args.verbose,
            save_transforms=args.save_transforms,
        )
        meta_path = out_path.with_suffix("").with_suffix(".json")
        if str(out_path).endswith(".nii.gz"):
            meta_path = Path(str(out_path)[: -len(".nii.gz")] + ".json")
        meta_path.write_text(json.dumps(result, indent=2))
        print(f"Saved: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
