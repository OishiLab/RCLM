from __future__ import annotations

import json
from pathlib import Path

import torch

from utils.condition import find_checkpoint, load_saved_args
from utils.models import ConditionEmbedder, ImageCondUNetSVF
from utils.morph import VecInt


def resolve_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models(model_dir: Path, device: torch.device):
    saved_args = load_saved_args(model_dir)
    checkpoint_path = find_checkpoint(model_dir)

    condition_input_dim = int(
        saved_args.get("condition_input_dim", 3 + len(saved_args.get("roi_dice_infos", [])))
    )
    condition_embedder = ConditionEmbedder(
        input_dim=condition_input_dim,
        hidden_dim=int(saved_args["condition_hidden_dim"]),
        out_dim=int(saved_args["condition_dim"]),
    )
    image_model = ImageCondUNetSVF(
        in_channels=1,
        z_dim=int(saved_args["condition_dim"]),
        base_ch=int(saved_args["base_channels"]),
        levels=int(saved_args["unet_levels"]),
        max_vel=float(saved_args["max_vel"]),
        film_in_decoder=bool(saved_args.get("film_in_decoder", False)),
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    image_model.load_state_dict(checkpoint["model"])
    condition_embedder.load_state_dict(checkpoint["condition_embedder"])
    image_model.to(device).eval()
    condition_embedder.to(device).eval()

    vecint = VecInt(
        nsteps=int(saved_args.get("vecint_steps", 7)),
        mode=saved_args.get("vecint_mode", "bilinear"),
        padding_mode=saved_args.get("vecint_padding_mode", "border"),
        align_corners=bool(saved_args.get("vecint_align_corners", True)),
    ).to(device)

    meta = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "saved_args": saved_args,
    }
    return image_model, condition_embedder, vecint, saved_args, meta


def dump_run_metadata(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
