"""Persistent nnInteractive session on the original CT array grid."""
from numbers import Integral
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def on_nn_device(method):
    """Use the NN device for CUDA work, then restore the VLM caller's device."""
    from functools import wraps
    @wraps(method)
    def guarded(self, *args, **kwargs):
        import torch
        with torch.cuda.device(self.device):
            return method(self, *args, **kwargs)
    return guarded


class NNInteractiveAPI:
    def __init__(self, ct: Path, model_folder: Path, device: str = "cuda:0"):
        self.ct_path = Path(ct).resolve()
        self.image = sitk.ReadImage(str(ct))
        if self.image.GetDimension() != 3 or self.image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError("CT must be a scalar 3D image")
        self.array = sitk.GetArrayFromImage(self.image).astype(np.float32)
        if not np.isfinite(self.array).all():
            raise ValueError("CT contains non-finite intensities")
        if not Path(model_folder).is_dir():
            raise ValueError("nnInteractive model folder does not exist")
        self.model_folder = Path(model_folder)
        self.device = device
        self.session = None
        self.target = None
        self.original_point = None
        self.prompt_history = []
        self.initialization_audit = dict(mode='fresh', nn_model_loads=0,
                                        initial_prediction_calls=0, correction_prediction_calls=0)

    def _check_point(self, point):
        if len(point) != 3 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in point):
            raise ValueError("Point must contain three integer array indices [z, y, x]")
        if any(v < 0 or v >= size for v, size in zip(point, self.array.shape)):
            raise ValueError(f"Point {point} is outside CT shape {self.array.shape}")

    def initialize_saved_baseline(self, point, path: Path) -> np.ndarray:
        """Use the exact saved mask without loading nnInteractive or predicting."""
        if self.target is not None or self.session is not None:
            raise RuntimeError('Initial segmentation has already been started')
        self._check_point(point)
        path = Path(path).resolve()
        image = sitk.ReadImage(str(path))
        for field in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
            if not np.allclose(getattr(image, field)(), getattr(self.image, field)(), rtol=0, atol=1e-5):
                raise ValueError('Saved baseline geometry differs from CT')
        mask = sitk.GetArrayFromImage(image)
        if not np.isin(mask, (0, 1)).all():
            raise ValueError('Saved baseline must be binary')
        self.target = mask.astype(np.uint8)
        self.original_point = tuple(int(v) for v in point)
        self.prompt_history = [dict(type='point', positive=True, point_zyx=list(self.original_point))]
        if __package__:
            from .session_state import file_sha256
        else:
            from session_state import file_sha256
        self.initialization_audit.update(mode='saved_baseline_lazy', baseline_path=str(path),
            baseline_sha256=file_sha256(path), state_source='saved mask plus registered original positive point')
        return self.mask()

    @on_nn_device
    def _create_session(self, target_mask=None):
        """Allocate the checkpoint/session only when prediction is needed."""
        import random
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        self.session = nnInteractiveInferenceSession(
            device=torch.device(self.device), use_torch_compile=False,
            verbose=False, torch_n_threads=4, do_autozoom=True,
            interactions_storage='blosc2', enable_undo=True,
        )
        self.session.initialize_from_trained_model_folder(str(self.model_folder))
        self.session.set_image(self.array[None])
        self.target = (torch.zeros(self.array.shape, dtype=torch.uint8) if target_mask is None
                       else torch.from_numpy(target_mask.copy()))
        self.session.set_target_buffer(self.target)
        self.initialization_audit['nn_model_loads'] += 1

    @on_nn_device
    def _ensure_session(self):
        if self.session is not None:
            return
        if self.target is None:
            raise RuntimeError('Initialize the segmentation first')
        mask = self.mask()
        self._create_session(mask)
        # Public import API writes the saved mask into both target and prev_seg.
        self.session.add_initial_seg_interaction(mask.copy(), run_prediction=False)
        self.session.add_point_interaction(self.original_point, include_interaction=True,
                                           run_prediction=False)
        # The original point is historical, not another queued correction.
        self.session.new_interaction_centers = []
        self.session.new_interaction_zoom_out_factors = []
        if not np.array_equal(self.mask(), mask):
            raise RuntimeError('Importing the saved baseline changed its mask')
        self.initialization_audit.update(state_import_prediction_calls=0,
            state_import='initial_seg import + original point, both run_prediction=False')

    @on_nn_device
    def initialize(self, point: tuple[int, int, int]) -> np.ndarray:
        """Run one positive point in [z, y, x]; return an independent binary mask."""
        if self.session is not None or self.target is not None:
            raise RuntimeError("Initial segmentation has already been started")
        self._check_point(point)
        self._create_session()
        self.session.add_point_interaction(tuple(int(v) for v in point),
                                           include_interaction=True, run_prediction=True)
        self.initialization_audit['initial_prediction_calls'] += 1
        self.original_point = tuple(int(v) for v in point)
        self.prompt_history.append(dict(type="point", positive=True, point_zyx=list(self.original_point)))
        return self.mask()

    def mask(self) -> np.ndarray:
        """Copy the current binary mask without changing the session or prompt state."""
        if self.target is None:
            raise RuntimeError("Initialize the segmentation first")
        values = self.target if isinstance(self.target, np.ndarray) else self.target.cpu().numpy()
        return (values > 0).astype(np.uint8)

    @on_nn_device
    def add_scribble(self, scribble: np.ndarray, *, positive: bool) -> np.ndarray:
        """Apply a binary 3D scribble on the original CT grid and predict again."""
        if self.target is None:
            raise RuntimeError("Initialize the segmentation first")
        scribble = np.asarray(scribble)
        if scribble.shape != self.array.shape or not np.isin(scribble, (0, 1)).all():
            raise ValueError("Scribble must be a binary mask matching the CT shape")
        if not scribble.any():
            raise ValueError("Scribble must not be empty")
        self._ensure_session()
        self.session.add_scribble_interaction(scribble.astype(np.uint8),
                                             include_interaction=positive)
        self.initialization_audit['correction_prediction_calls'] += 1
        self.prompt_history.append(dict(type="scribble", positive=positive, voxels_zyx=np.argwhere(scribble).tolist()))
        return self.mask()

    @on_nn_device
    def add_point(self, point: tuple[int, int, int], *, positive: bool) -> np.ndarray:
        """Apply one positive/negative point on the original [z, y, x] grid."""
        if self.target is None:
            raise RuntimeError("Initialize the segmentation first")
        self._check_point(point)
        self._ensure_session()
        self.session.add_point_interaction(tuple(int(v) for v in point),
                                           include_interaction=positive, run_prediction=True)
        self.initialization_audit['correction_prediction_calls'] += 1
        self.prompt_history.append(dict(type="point", positive=positive, point_zyx=[int(v) for v in point]))
        return self.mask()

    @on_nn_device
    def snapshot(self, folder: Path) -> dict:
        """Save a pre-action baseline independently of the live session buffers."""
        self._ensure_session()
        if __package__:
            from .session_state import save_snapshot
        else:
            from session_state import save_snapshot
        return save_snapshot(self, folder)

    @on_nn_device
    def restore(self, folder: Path) -> dict:
        self._ensure_session()
        if __package__:
            from .session_state import restore_snapshot
        else:
            from session_state import restore_snapshot
        return restore_snapshot(self, folder)

    def save_mask(self, path: Path) -> Path:
        """Save on the original CT grid, including spacing, origin and direction."""
        image = sitk.GetImageFromArray(self.mask())
        image.CopyInformation(self.image)
        sitk.WriteImage(image, str(path))
        return Path(path)
