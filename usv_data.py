"""Episode indexing and the shared offline/Unity observation representation."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OBS_NAMES = ("BoundingBoxSensor", "CameraSensor", "SegmentationSensor", "VectorSensor_size7")
STATE_DIM = 36 + 7 + 64 + 3 * 6 * 6
FEATURE_VERSION = "bbox36-vector7-qwen64-seg6-v1"
CONTINUE, TERMINATED, TRUNCATED, START = range(4)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class Episode:
    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    status: np.ndarray

    def __post_init__(self):
        n = len(self.action)
        if (n < 1 or self.action.shape != (n, 2) or self.state.ndim != 2
                or len(self.state) != n + 1 or self.reward.shape != (n,)
                or self.status.shape != (n,)):
            raise ValueError("Expected N transitions and N+1 observation rows")
        if np.any(self.status[:-1] != CONTINUE) or self.status[-1] not in (TERMINATED, TRUNCATED):
            raise ValueError("An episode must have exactly one boundary, on its last transition")
        if not all(np.isfinite(x).all() for x in (self.state, self.action, self.reward)):
            raise ValueError("Episode contains nonfinite data")

    def transitions(self):
        return dict(state=self.state[:-1], action=self.action, reward=self.reward,
                    next_state=self.state[1:], terminal=(self.status == TERMINATED).astype(np.float32),
                    next_action=np.concatenate((self.action[1:], np.zeros_like(self.action[:1]))),
                    next_action_valid=(self.status == CONTINUE).astype(np.float32))

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, state=self.state, action=self.action,
                            reward=self.reward, status=self.status)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["state"], z["action"], z["reward"], z["status"])


def episode_from_raw(z, state):
    pad, done, trunc = (z[key] for key in ("padding_mask", "done", "max_reached"))
    if not pad[-1] or pad[:-1].any() or not done[-1] or not trunc[-1]:
        raise ValueError("Expected a single trailing next-observation row")
    if (trunc[:-1] & ~done[:-1]).any():
        raise ValueError("Truncated transitions must be episode boundaries")
    status = np.where(done[:-1], np.where(trunc[:-1], TRUNCATED, TERMINATED), CONTINUE)
    return Episode(state, z["action"][:-1], z["reward"][:-1], status)


def split_files(files, seed):
    files = sorted(files)
    if len(files) < 3:
        raise ValueError("At least three episodes are needed for a train/validation/test split")
    order = np.random.default_rng(seed).permutation(len(files))
    heldout = max(1, len(files) // 10)
    return {name: [files[i].name for i in indices] for name, indices in
            zip(("val", "test", "train"), np.split(order, [heldout, 2 * heldout]))}


def load_split(cache, split):
    cache = Path(cache)
    manifest = read_json(cache / "manifest.json")
    if manifest["feature_version"] != FEATURE_VERSION:
        raise ValueError("Observation feature version does not match this code")
    return [Episode.load(cache / name) for name in manifest["splits"][split]]


def observation_stats(episodes):
    state = np.concatenate([ep.state for ep in episodes])
    return dict(state_mean=state.mean(0), state_std=state.std(0).clip(min=.01),
                state_min=state.min(0), state_max=state.max(0))


def replay(episodes, stats):
    fields = [ep.transitions() for ep in episodes]
    data = {k: np.concatenate([field[k] for field in fields]) for k in fields[0]}
    for k in ("state", "next_state"):
        data[k] = (data[k] - stats["state_mean"]) / stats["state_std"]
    lengths = [len(ep.action) for ep in episodes]
    data["episode_start"] = np.repeat(np.cumsum([0] + lengths[:-1]), lengths)
    data["previous_action"] = np.concatenate([
        np.concatenate((np.zeros_like(ep.action[:1]), ep.action[:-1])) for ep in episodes])
    return data


def windows(episodes, length, overlap):
    if not 0 <= overlap < length:
        raise ValueError("Require 0 <= overlap < chunk length")
    for ep in episodes:
        for start in range(0, len(ep.action), length - overlap):
            end = min(start + length, len(ep.action))
            yield ep, start, end, overlap if start else 0
            if end == len(ep.action):
                break


def load_qwen(model_dir, device, *, training=False):
    from transformers import Qwen3VLForConditionalGeneration

    device = torch.device(device)
    dtype = "auto"
    if device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                # Gradients through a BF16-pretrained model can overflow in FP16.
                dtype = torch.float32 if training else torch.float16
    return Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=dtype)


class ObservationEncoder:
    """Freeze Qwen vision, pool patch/hidden axes, and retain spatial segmentation."""

    def __init__(self, model_dir, device):
        from transformers import AutoProcessor

        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True).image_processor
        model = load_qwen(model_dir, self.device)
        self.vision = model.model.visual.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, bbox, camera, segmentation, vector, batch_size=32):
        from PIL import Image

        features = []
        for start in range(0, len(camera), batch_size):
            frames = camera[start:start + batch_size].transpose(0, 2, 3, 1)
            images = [Image.fromarray(frame.clip(0, 255).astype(np.uint8)) for frame in frames]
            pixels = self.processor(images=images, return_tensors="pt").to(self.device)
            grid = pixels["image_grid_thw"]
            vision = self.vision(pixels["pixel_values"].to(self.vision.dtype),
                                 grid_thw=grid, return_dict=True).pooler_output
            counts = (grid.prod(-1) // self.vision.spatial_merge_size**2).tolist()
            pooled = torch.stack([patches.float().mean(0) for patches in vision.split(counts)])
            features.append(F.adaptive_avg_pool1d(pooled.unsqueeze(1), 64).squeeze(1).cpu())
        seg = F.adaptive_avg_pool2d(torch.from_numpy(segmentation).float(), (6, 6)).flatten(1)
        return np.concatenate((bbox.reshape(len(bbox), 36), vector,
                               torch.cat(features).numpy(), seg.numpy()), axis=1).astype(np.float32)
