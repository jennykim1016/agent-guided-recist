"""Lossless snapshots using the existing segment_initial.py storage strategy.

These are local snapshots for the same initialized nnInteractive source/model,
not an official portable session export.
"""
import copyreg
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import numpy as np

STATE_FIELDS = (
    "current_interaction_intensity", "new_interaction_centers",
    "new_interaction_zoom_out_factors", "_dirty_channels", "_last_paste_bbox", "_undo_log",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interaction_digest(array):
    digest = hashlib.sha256()
    for channel in range(array.shape[0]):
        for z in range(0, array.shape[1], 16):
            digest.update(np.ascontiguousarray(array[channel:channel + 1, z:z + 16]).tobytes())
    return digest.hexdigest()


def array_digest(array):
    digest = hashlib.sha256()
    for z in range(0, array.shape[0], 16):
        digest.update(np.ascontiguousarray(array[z:z + 16]).tobytes())
    return digest.hexdigest()


def save_snapshot(backend, folder: Path) -> dict:
    """Persist the mask, prompt history and actual interaction/runtime state."""
    import blosc2
    import torch

    session = backend.session
    if session is None or backend.target is None:
        raise RuntimeError("Initialize nnInteractive before taking a snapshot")
    session._finish_preprocessing_and_initialize_interactions()
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    backend.save_mask(folder / "mask.nii.gz")
    # Undo records include compressed NDArray regions. Preserve their lossless frames.
    copyreg.pickle(blosc2.NDArray, lambda array: (blosc2.ndarray_from_cframe, (array.to_cframe(), True)))
    session.interactions.save(str(folder / "interactions.b2nd"))
    torch.save({name: getattr(session, name) for name in STATE_FIELDS}, folder / "runtime.pt")
    digest = interaction_digest(session.interactions)
    if interaction_digest(blosc2.open(str(folder / "interactions.b2nd"), mode="r")) != digest:
        raise RuntimeError("Saved interaction tensor failed lossless verification")
    (folder / "prompts.json").write_text(json.dumps(backend.prompt_history, indent=2) + "\n", encoding="utf-8")
    image = backend.image
    metadata = dict(
        nninteractive_version=importlib.metadata.version("nnInteractive"),
        session_source_sha256=file_sha256(inspect.getfile(type(session))),
        model_folder=str(backend.model_folder), ct_path=str(backend.ct_path),
        ct_values_sha256=array_digest(backend.array),
        original_point_zyx=backend.original_point, shape_zyx=list(backend.array.shape),
        spacing_xyz_mm=list(image.GetSpacing()), origin_xyz_mm=list(image.GetOrigin()),
        direction_xyz=list(image.GetDirection()), runtime_fields=list(STATE_FIELDS),
        channel_mapping=session.channel_mapping, interaction_decay=session.interaction_decay,
        interaction_shape=list(session.interactions.shape), interaction_values_sha256=digest,
        file_sha256={name: file_sha256(folder / name) for name in
                     ("mask.nii.gz", "interactions.b2nd", "runtime.pt", "prompts.json")},
        compatibility="Same initialized CT, nnInteractive source and checkpoint required",
        official_session_export=False,
    )
    (folder / "state.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return dict(folder=str(folder), mask_path=str(folder / "mask.nii.gz"),
                state_path=str(folder / "state.json"), prompts_path=str(folder / "prompts.json"))


def restore_snapshot(backend, folder: Path) -> dict:
    """Restore mask, interaction tensor, runtime/undo and prompt history without inference."""
    import blosc2
    import SimpleITK as sitk
    import torch

    session = backend.session
    if session is None or backend.target is None:
        raise RuntimeError("Restore requires an initialized nnInteractive session")
    session._finish_preprocessing_and_initialize_interactions()
    folder = Path(folder)
    metadata = json.loads((folder / "state.json").read_text())
    if (metadata["nninteractive_version"] != importlib.metadata.version("nnInteractive")
            or metadata["session_source_sha256"] != file_sha256(inspect.getfile(type(session)))
            or Path(metadata["model_folder"]).resolve() != backend.model_folder.resolve()
            or metadata["ct_values_sha256"] != array_digest(backend.array)):
        raise ValueError("Snapshot CT, model folder or nnInteractive source/version differs")
    if set(metadata["file_sha256"]) != {"mask.nii.gz", "interactions.b2nd", "runtime.pt", "prompts.json"}:
        raise ValueError("Snapshot checksum manifest is incomplete")
    for name, expected in metadata["file_sha256"].items():
        if file_sha256(folder / name) != expected:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    if (list(session.interactions.shape) != metadata["interaction_shape"]
            or json.loads(json.dumps(session.channel_mapping)) != metadata["channel_mapping"]
            or session.interaction_decay != metadata["interaction_decay"]
            or tuple(backend.target.shape) != tuple(metadata["shape_zyx"])):
        raise ValueError("Snapshot interaction layout, decay or target shape differs")
    mask_image = sitk.ReadImage(str(folder / "mask.nii.gz"))
    for field in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(mask_image, field)(), getattr(backend.image, field)(), rtol=0, atol=1e-5):
            raise ValueError("Snapshot mask geometry differs from CT")
    mask = sitk.GetArrayFromImage(mask_image)
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("Snapshot mask must be binary")
    interactions = blosc2.open(str(folder / "interactions.b2nd"), mode="r")
    if interaction_digest(interactions) != metadata["interaction_values_sha256"]:
        raise ValueError("Snapshot interaction values differ")
    # Deserialize only this pipeline's own checksum-verified local snapshot.
    runtime = torch.load(folder / "runtime.pt", map_location="cpu", weights_only=False)
    if set(runtime) != set(STATE_FIELDS):
        raise ValueError("Snapshot runtime fields differ")
    prompts = json.loads((folder / "prompts.json").read_text())
    if not isinstance(prompts, list):
        raise ValueError("Snapshot prompt history must be a list")
    original_point = metadata["original_point_zyx"]
    if not isinstance(original_point, list) or len(original_point) != 3:
        raise ValueError("Snapshot original point is missing")
    # All validation precedes mutation of the live session.
    backend.target.copy_(torch.from_numpy(mask.copy()))
    session.interactions = interactions.copy()
    for name in STATE_FIELDS:
        setattr(session, name, runtime[name])
    session.set_target_buffer(backend.target)
    backend.prompt_history = prompts
    backend.original_point = tuple(original_point)
    if not np.array_equal(backend.mask(), mask) or interaction_digest(session.interactions) != metadata["interaction_values_sha256"]:
        raise RuntimeError("Restored mask or interaction tensor differs")
    return dict(restored=True, prediction_run=False, mask_exact=True, interaction_tensor_exact=True,
                prompt_count=len(prompts), snapshot_path=str(folder))
