"""The GUI and evaluator validate the same checkpoint contract."""

import torch

from .model import ModelConfig, RecurrentJEPA

# Keep the released augmented model and optimizer state compatible.
FORMAT = "phase2b2d_plus.k1.train.v1"


def load_model(path, manifest, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("Expected a Recurrent JEPA trainer checkpoint.")
    contract = state["contract"]
    if manifest["schema"] != contract["schema"] or any(
        contract["data"][k] != manifest["splits"][k] for k in ("train", "val")
    ):
        raise ValueError(
            "Dataset differs from the checkpoint. Check --scale, --data and --checkpoint."
        )
    model = RecurrentJEPA(ModelConfig(**contract["model"]))
    model.load_state_dict(state["model"], strict=True)
    meta = {
        "step": state["step"],
        "training_best": state["best"],
        "checkpoint": path.name,
        "validation_episodes": contract["recipe"]["val_episodes"],
        "config": contract["model"],
    }
    del state
    return model.eval().requires_grad_(False).to(device), meta
