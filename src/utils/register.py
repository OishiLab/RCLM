"""Register skull-stripped T1 images to MNI with ANTsPy TRSAA.

``trsaa`` in filenames refers to ANTsPy ``type_of_transform="TRSAA"``:
Translation → Rigid → Similarity → Affine → Affine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


DEFAULT_TRANSFORM = "TRSAA"
# Recommended when using TRSAA (see ANTsPy docs).
DEFAULT_REG_ITERATIONS = (40, 20, 0)
DEFAULT_MNI_NAME = "MNI_FULL.nii.gz"


def _import_ants():
    try:
        import ants
    except ImportError as exc:
        raise ImportError(
            "ANTsPy is required for registration. Install with:\n"
            "  uv sync --extra register\n"
            "or:\n"
            "  uv pip install antspyx"
        ) from exc
    return ants


def mni_template_path(template_dir: Path | str | None = None) -> Path:
    """Resolve ``MNI_FULL.nii.gz`` under ``template/`` (or an explicit template dir)."""
    if template_dir is not None:
        path = Path(template_dir) / DEFAULT_MNI_NAME
        if path.is_file():
            return path
        raise FileNotFoundError(f"MNI template not found: {path}")

    repo_template = Path(__file__).resolve().parents[2] / "template" / DEFAULT_MNI_NAME
    if repo_template.is_file():
        return repo_template

    cwd_template = Path("template") / DEFAULT_MNI_NAME
    if cwd_template.is_file():
        return cwd_template.resolve()

    raise FileNotFoundError(
        f"MNI template not found. Place {DEFAULT_MNI_NAME} under template/ "
        "or pass --mni / -t explicitly."
    )


def registered_output_name(input_path: Path, suffix: str = "MNI_trsaa") -> str:
    name = input_path.name
    if name.endswith(".nii.gz"):
        stem = name[: -len(".nii.gz")]
        ext = ".nii.gz"
    elif name.endswith(".nii"):
        stem = name[: -len(".nii")]
        ext = ".nii"
    else:
        stem, ext = name, ".nii.gz"

    for marker in ("_MNI_trsaa", "_MNI_syn", "_MNI_rigid", "_MNI"):
        if stem.endswith(marker):
            stem = stem[: -len(marker)]
            break
    return f"{stem}_{suffix}{ext}"


def register_trsaa(
    moving_path: Path | str,
    fixed_path: Path | str,
    output_path: Path | str,
    *,
    reg_iterations: Sequence[int] = DEFAULT_REG_ITERATIONS,
    verbose: bool = False,
    save_transforms: bool = False,
) -> dict:
    """Register ``moving`` to ``fixed`` with TRSAA and write the warped NIfTI.

    Returns a dict with output path and (optional) forward transform paths.
    """
    ants = _import_ants()
    moving_path = Path(moving_path)
    fixed_path = Path(fixed_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not moving_path.is_file():
        raise FileNotFoundError(f"Moving image not found: {moving_path}")
    if not fixed_path.is_file():
        raise FileNotFoundError(f"Fixed (MNI) image not found: {fixed_path}")

    fixed = ants.image_read(str(fixed_path))
    moving = ants.image_read(str(moving_path))

    outprefix = str(output_path.parent / (output_path.name.replace(".nii.gz", "").replace(".nii", "") + "_"))
    registration = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform=DEFAULT_TRANSFORM,
        reg_iterations=tuple(int(x) for x in reg_iterations),
        outprefix=outprefix,
        verbose=verbose,
    )
    ants.image_write(registration["warpedmovout"], str(output_path))

    fwd = list(registration.get("fwdtransforms") or [])
    inv = list(registration.get("invtransforms") or [])

    transform_dir = None
    if save_transforms:
        transform_dir = output_path.parent / (output_path.name.replace(".nii.gz", "").replace(".nii", "") + "_transforms")
        transform_dir.mkdir(parents=True, exist_ok=True)
        saved_fwd = []
        for i, tfm in enumerate(fwd):
            src = Path(tfm)
            dst = transform_dir / f"fwd_{i}_{src.name}"
            if src.is_file():
                dst.write_bytes(src.read_bytes())
                saved_fwd.append(str(dst))
        fwd = saved_fwd

    return {
        "output": str(output_path),
        "fixed": str(fixed_path),
        "moving": str(moving_path),
        "transform": DEFAULT_TRANSFORM,
        "reg_iterations": list(reg_iterations),
        "fwdtransforms": fwd,
        "invtransforms": inv,
        "transform_dir": str(transform_dir) if transform_dir else None,
    }


def register_to_mni(
    moving_path: Path | str,
    output_path: Path | str | None = None,
    *,
    mni_path: Path | str | None = None,
    template_dir: Path | str | None = None,
    reg_iterations: Sequence[int] = DEFAULT_REG_ITERATIONS,
    verbose: bool = False,
    save_transforms: bool = False,
) -> dict:
    """Convenience wrapper: register an image to ``MNI_FULL.nii.gz`` with TRSAA."""
    moving_path = Path(moving_path)
    fixed_path = Path(mni_path) if mni_path else mni_template_path(template_dir)
    if output_path is None:
        raise ValueError("output_path is required")
    return register_trsaa(
        moving_path,
        fixed_path,
        output_path,
        reg_iterations=reg_iterations,
        verbose=verbose,
        save_transforms=save_transforms,
    )
