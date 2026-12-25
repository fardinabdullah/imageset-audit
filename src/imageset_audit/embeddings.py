"""Describe images with numbers from a pretrained neural network.

An embedding is a list of numbers (here 512) that describes what an image shows.
Images with similar content get similar numbers. This module needs PyTorch:
pip install -e ".[ml]"
"""

from collections.abc import Iterator

import numpy as np
from PIL import Image

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet values


def _load(file: str, size: int) -> np.ndarray:
    """Return one image as a 3 x size x size array, or zeros if it is unreadable."""
    try:
        with Image.open(file) as image:
            image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, np.float32) / 255
    except Exception:  # the basic checks report unreadable files, with the reason
        return np.zeros((3, size, size), np.float32)
    return ((pixels - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)


def embed_images(files: list[str], size: int = 224, batch: int = 64) -> np.ndarray:
    """Return one 512-number embedding of length 1 per image, from ResNet-18.

    A dot product of two embeddings is then their cosine similarity: 1 means the
    same direction (very similar content), 0 means unrelated.
    """
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()  # remove the last layer, which names ImageNet classes
    model.eval().to(device)

    def batches() -> Iterator[np.ndarray]:
        for start in range(0, len(files), batch):
            yield np.stack([_load(file, size) for file in files[start : start + batch]])

    with torch.inference_mode():
        parts = [model(torch.from_numpy(b).to(device)).cpu().numpy() for b in batches()]
    vectors = np.concatenate(parts)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
