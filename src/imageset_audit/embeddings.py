"""Describe images with numbers from a pretrained neural network.

An embedding is a list of numbers that describes what an image shows.
Images with similar content get similar numbers. This module needs PyTorch:
pip install -e ".[embeddings]"
"""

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


def _load_model(name: str, size: int):
    """Return a pretrained network without its last layer, which names the classes."""
    if name == "resnet18":  # small and quick; used to find similar images
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()
        return model
    if name == "dinov2":  # slower but understands content better; used for label checks
        import timm

        return timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=size
        )
    raise ValueError(f"Unknown model: {name}")


def embed_images(
    files: list[str], size: int = 224, model: str = "resnet18", batch: int = 64
) -> np.ndarray:
    """Return one embedding of length 1 per image (512 or 384 numbers).

    A dot product of two embeddings is then their cosine similarity: 1 means the
    same direction (very similar content), 0 means unrelated.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = _load_model(model, size).eval().to(device)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(files), batch):
            images = np.stack([_load(file, size) for file in files[start : start + batch]])
            parts.append(network(torch.from_numpy(images).to(device)).cpu().numpy())
    vectors = np.concatenate(parts)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
