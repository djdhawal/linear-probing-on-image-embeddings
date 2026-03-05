import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import zipfile
import threading


# ===========================
# Shared image loading and extraction pipeline
# ===========================
class ZipImageLoader:
    """Thread-safe image loading from a zip archive."""

    def __init__(self, archive_path: str, max_workers: int = 4):
        self.archive_path = archive_path
        self.max_workers = max_workers
        self._thread_local = threading.local()

    def _get_archive(self):
        if not hasattr(self._thread_local, "archive"):
            self._thread_local.archive = zipfile.ZipFile(self.archive_path, "r")
        return self._thread_local.archive

    def load_image(self, sample: tuple[str, int]):
        img_path, label = sample
        try:
            archive = self._get_archive()
            with archive.open(img_path) as f:
                img = Image.open(f).convert("RGB")
            return img, label, img_path
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return None


def _batched_extract(
    all_samples: list[tuple[str, int]],
    archive_path: str,
    batch_size: int,
    max_workers: int,
    desc: str,
    process_batch_fn,
) -> dict:
    """
    Common batched extraction pipeline used by both ResNet and ViT.

    Args:
        all_samples: List of (image_path_in_zip, label) tuples.
        archive_path: Path to the zip archive containing images.
        batch_size: Images per forward pass.
        max_workers: Threads for parallel image loading.
        desc: Progress bar description.
        process_batch_fn: Callable(images: list[PIL.Image]) -> dict[layer_key, np.ndarray].
            Returns activations per layer for the batch.

    Returns:
        {
            "activations": {layer_key: np.ndarray [n_images, d]},
            "labels": np.ndarray [n_images],
            "paths": np.ndarray [n_images],
        }
    """
    loader = ZipImageLoader(archive_path, max_workers)
    all_acts: dict = {}
    all_labels: list = []
    all_paths: list = []

    total = len(all_samples)
    pbar = tqdm(total=total, desc=desc)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i in range(0, total, batch_size):
            batch_samples = all_samples[i : i + batch_size]
            results = list(executor.map(loader.load_image, batch_samples))
            results = [r for r in results if r is not None]

            if not results:
                pbar.update(len(batch_samples))
                continue

            images, batch_labels, batch_paths = zip(*results)

            batch_acts = process_batch_fn(list(images))

            for key, arr in batch_acts.items():
                if key not in all_acts:
                    all_acts[key] = []
                all_acts[key].append(arr)

            all_labels.extend(batch_labels)
            all_paths.extend(batch_paths)
            pbar.update(len(batch_samples))

    pbar.close()

    return {
        "activations": {key: np.vstack(arrs) for key, arrs in all_acts.items()},
        "labels": np.array(all_labels),
        "paths": np.array(all_paths),
    }


# ===========================
# ResNet: hook-based activation capture
# ===========================
DEFAULT_RESNET_LAYERS = ["layer1", "layer2", "layer3", "layer4"]


class ActivationCache:
    """Registers forward hooks on specified layers and stores their outputs."""

    def __init__(self, model: nn.Module, layer_names: list[str]):
        self.model = model
        self.layer_names = layer_names
        self.activations: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        self._register_hooks()

    def _register_hooks(self):
        named_modules = dict(self.model.named_modules())
        for name in self.layer_names:
            if name not in named_modules:
                raise ValueError(
                    f"Layer '{name}' not found. "
                    "Use get_hookable_layer_names() to list options."
                )
            hook = named_modules[name].register_forward_hook(self._make_hook(name))
            self._hooks.append(hook)

    def _make_hook(self, name: str):
        def hook_fn(module, input, output):
            if output.dim() == 4:
                pooled = output.mean(dim=[2, 3])  # [batch, channels]
            else:
                pooled = output
            self.activations[name] = pooled.detach()
        return hook_fn

    def clear(self):
        self.activations.clear()

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def get_hookable_layer_names(model: nn.Module):
    """Print all named modules so you can pick which ones to hook."""
    for name, module in model.named_modules():
        print(f"{name:40s} -> {module.__class__.__name__}")


def extract_resnet_embeddings(
    all_samples: list[tuple[str, int]],
    model: nn.Module,
    preprocess,
    layer_names: list[str],
    device: torch.device,
    batch_size: int = 128,
    archive_path: str = "",
    max_workers: int = 4,
) -> dict:
    """
    Extract activations from multiple ResNet layers for all images.

    Uses forward hooks to capture intermediate layer outputs in a single
    forward pass, then global-average-pools spatial dimensions.
    """
    cache = ActivationCache(model, layer_names)

    def process_batch(images):
        batch_tensor = torch.stack([preprocess(img) for img in images])
        if device.type == "cuda":
            batch_tensor = batch_tensor.half().to(device, non_blocking=True)
        else:
            batch_tensor = batch_tensor.to(device)

        cache.clear()
        with torch.no_grad():
            model(batch_tensor)

        return {
            name: cache.activations[name].float().cpu().numpy()
            for name in layer_names
        }

    result = _batched_extract(
        all_samples=all_samples,
        archive_path=archive_path,
        batch_size=batch_size,
        max_workers=max_workers,
        desc="Extracting ResNet embeddings",
        process_batch_fn=process_batch,
    )

    cache.remove_hooks()
    return result


# ===========================
# ViT: CLS token extraction via output_hidden_states
# ===========================
def extract_vit_embeddings(
    all_samples: list[tuple[str, int]],
    model,
    processor,
    layers: list[int],
    device: torch.device,
    batch_size: int = 64,
    archive_path: str = "",
    max_workers: int = 4,
) -> dict:
    """
    Extract CLS token hidden states from specified ViT layers.

    Uses output_hidden_states=True to get all layer outputs, then
    extracts the CLS token (index 0) from each requested layer.
    """
    def process_batch(images):
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"]
        if device.type == "cuda":
            pixel_values = pixel_values.half()
        pixel_values = pixel_values.to(device, non_blocking=True)

        with torch.no_grad():
            outputs = model(pixel_values, output_hidden_states=True)

        # hidden_states[0] = patch embeddings, hidden_states[i] = block i output
        # CLS token is index 0 along the sequence dimension
        return {
            layer: outputs.hidden_states[layer + 1][:, 0, :].float().cpu().numpy()
            for layer in layers
        }

    return _batched_extract(
        all_samples=all_samples,
        archive_path=archive_path,
        batch_size=batch_size,
        max_workers=max_workers,
        desc="Extracting ViT embeddings",
        process_batch_fn=process_batch,
    )
