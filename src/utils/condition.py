from __future__ import annotations

import numpy as np

ROI_ORDER = ("LateralVentricle", "Amyg", "Hippo", "SylvianFissureExt")


def parse_sex(value: str | int | float) -> float:
    """Map sex to model encoding: F/female/0 -> 0.0, M/male/1 -> 1.0."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if v in (0.0, 1.0):
            return v
        raise ValueError(f"Numeric sex must be 0 (F) or 1 (M), got {value!r}")
    text = str(value).strip().lower()
    if text in {"f", "female", "0"}:
        return 0.0
    if text in {"m", "male", "1"}:
        return 1.0
    raise ValueError(f"Unrecognized sex value: {value!r} (use F/M or 0/1)")


def condition_has_roi_change_flag(saved_args: dict) -> bool:
    roi_infos = saved_args.get("roi_dice_infos", [])
    return bool(saved_args.get("condition_roi_change_available_flag", False)) or int(
        saved_args.get("condition_input_dim", 3 + len(roi_infos))
    ) == 4 + len(roi_infos)


def roi_columns(saved_args: dict) -> list[str]:
    cols = saved_args.get("condition_roi_change_rate_columns") or saved_args.get("roi_dice_columns")
    if cols:
        return [str(c) for c in cols]
    return [str(info["column"]) for info in saved_args.get("roi_dice_infos", [])]


def resolve_roi_change_rates(
    *,
    columns: list[str],
    vcr_by_roi: dict[str, float] | None,
    force_disable: bool,
) -> tuple[np.ndarray, bool, str]:
    """Return (rates, use_roi_change_flag, mode_label).

    Priority:
      1. force_disable (--no-roi-change) -> zeros, flag off
      2. all per-ROI --vcr-* provided -> explicit rates, flag on
      3. otherwise -> zeros, flag off (runs as RCLM w/o VCR)

    Partial ``--vcr-*`` sets raise ``ValueError`` (all ROIs required for VCR).
    """
    n = len(columns)
    if force_disable:
        return np.zeros(n, dtype=np.float32), False, "zeroed(--no-roi-change)"

    if vcr_by_roi:
        missing = [col for col in columns if col not in vcr_by_roi]
        if missing:
            provided = [col for col in columns if col in vcr_by_roi]
            raise ValueError(
                "VCR conditioning requires all ROI change rates. "
                f"Provided: {provided or 'none'}; missing: {missing}. "
                "Set every --vcr-* option, or omit all of them to run without VCR."
            )
        rates = np.asarray([float(vcr_by_roi[col]) for col in columns], dtype=np.float32)
        return rates, True, "explicit(--vcr-*)"

    return np.zeros(n, dtype=np.float32), False, "zeroed(default)"


def build_condition(
    *,
    sex: float,
    age: float,
    years: float,
    saved_args: dict,
    roi_change_rates: np.ndarray,
    use_roi_change: bool,
) -> np.ndarray:
    eps = float(saved_args.get("eps", 1e-6))
    max_delta_years = float(saved_args.get("max_delta_years", 1.0))
    elapsed_years_scaled = float(years) / max(float(max_delta_years), eps)

    rates = np.asarray(roi_change_rates, dtype=np.float32).reshape(-1)
    columns = roi_columns(saved_args)
    if rates.size != len(columns):
        raise ValueError(f"Expected {len(columns)} ROI change rates, got {rates.size}")

    parts = [
        np.array([float(sex), float(age) / 100.0, elapsed_years_scaled], dtype=np.float32),
        rates.astype(np.float32),
    ]
    if condition_has_roi_change_flag(saved_args):
        parts.append(np.array([1.0 if use_roi_change else 0.0], dtype=np.float32))

    condition = np.concatenate(parts).astype(np.float32)
    expected = int(saved_args.get("condition_input_dim", condition.size))
    if condition.size != expected:
        raise ValueError(f"Condition dim mismatch: got {condition.size}, expected {expected}")
    return condition


def load_saved_args(model_dir) -> dict:
    import json
    from pathlib import Path

    model_dir = Path(model_dir)
    args_path = model_dir / "args.json"
    if not args_path.is_file():
        raise FileNotFoundError(
            f"Missing {args_path}. Place args.json next to rclm.pth "
            "(extracted from the training checkpoint extra['args'])."
        )
    return json.loads(args_path.read_text())


def find_checkpoint(model_dir) -> "Path":
    from pathlib import Path

    model_dir = Path(model_dir)
    for name in ("rclm.pth", "best.pth", "checkpoint.pth", "model.pth"):
        path = model_dir / name
        if path.is_file():
            return path
    matches = sorted(model_dir.glob("*.pth"))
    if not matches:
        raise FileNotFoundError(f"No .pth checkpoint found under {model_dir}")
    return matches[0]
