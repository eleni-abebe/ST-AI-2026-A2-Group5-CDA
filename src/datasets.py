"""Dataset loaders, ResNet-50 feature extraction, and synthetic verification stream."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from .swarm_cda import DomainData


OFFICE_HOME_DOMAINS = ["Art", "Clipart", "Product", "Real World"]
# `real` is the labeled source D_0 (conventional choice); remaining domains arrive sequentially.
DOMAINNET_DOMAINS = ["real", "clipart", "painting", "sketch", "infograph", "quickdraw"]
DOMAINNET126_DOMAINS = ["real", "clipart", "painting", "sketch"]


class _FixedClassImageFolder(datasets.ImageFolder):
    """ImageFolder whose class->index mapping is fixed externally.

    Guarantees that label `c` means the same category in every domain, and allows
    restricting DomainNet to the 126-class subset via a class-list file.
    """

    def __init__(self, root: str, class_names: Sequence[str], transform=None) -> None:
        self._fixed_classes = list(class_names)
        super().__init__(root, transform=transform)

    def find_classes(self, directory: str) -> Tuple[List[str], Dict[str, int]]:
        missing = [c for c in self._fixed_classes if not (Path(directory) / c).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} class folder(s) missing in {directory}, e.g. {missing[:5]}"
            )
        return self._fixed_classes, {c: i for i, c in enumerate(self._fixed_classes)}


def _resolve_class_names(root: Path, domain_names: Sequence[str], class_list: Optional[str]) -> List[str]:
    """Return the shared, sorted class list used for every domain."""
    if class_list:
        names = [ln.strip() for ln in Path(class_list).read_text(encoding="utf-8").splitlines() if ln.strip()]
        return sorted(dict.fromkeys(names))
    first = root / domain_names[0]
    if not first.exists():
        raise FileNotFoundError(f"Expected domain folder not found: {first}")
    names = sorted(p.name for p in first.iterdir() if p.is_dir())
    for dom in domain_names[1:]:
        dom_dir = root / dom
        if dom_dir.exists():
            other = sorted(p.name for p in dom_dir.iterdir() if p.is_dir())
            if other != names:
                raise ValueError(
                    f"Class folders of '{dom}' differ from '{domain_names[0]}'. "
                    "Pass --class-list to fix a shared label space."
                )
    return names


def stratified_split_indices(
    labels: np.ndarray,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices stratified by class label into train, val, and test subsets."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        n = len(c_idx)
        n_train = max(1, int(round(train_ratio * n)))
        n_val = max(1, int(round(val_ratio * n)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_idx.append(c_idx[:n_train])
        val_idx.append(c_idx[n_train : n_train + n_val])
        test_idx.append(c_idx[n_train + n_val :])

    return (
        np.concatenate(train_idx),
        np.concatenate(val_idx),
        np.concatenate(test_idx),
    )


def extract_resnet50_features_for_root(
    dataset_root: str | Path,
    domain_names: Sequence[str],
    cache_dir: str | Path,
    batch_size: int = 64,
    num_workers: int = 2,
    device: Optional[torch.device] = None,
    class_list: Optional[str] = None,
) -> Dict[str, Path]:
    """Extract and cache frozen ResNet-50 (ImageNet1K_V2) 2048-D features per domain.

    The backbone is ImageNet-pretrained and never fine-tuned. Features are stored as
    float16 to halve disk/RAM (DomainNet has ~0.6M images) and cast back to float32 on load.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    root = Path(dataset_root)
    class_names = _resolve_class_names(root, domain_names, class_list)
    print(f"Using {len(class_names)} shared classes across {len(domain_names)} domains.")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    weights = models.ResNet50_Weights.IMAGENET1K_V2
    backbone = models.resnet50(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.to(device).eval()

    saved: Dict[str, Path] = {}
    for dom in domain_names:
        out_file = cache_path / f"{dom.replace(' ', '_')}.pt"
        if out_file.exists():
            saved[dom] = out_file
            continue

        dom_dir = root / dom
        if not dom_dir.exists():
            raise FileNotFoundError(f"Expected domain folder not found: {dom_dir}")

        ds = _FixedClassImageFolder(str(dom_dir), class_names, transform=transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        feats_list, labels_list = [], []
        with torch.no_grad():
            for imgs, lbls in loader:
                imgs = imgs.to(device)
                feats = backbone(imgs).cpu().to(torch.float16)
                feats_list.append(feats)
                labels_list.append(lbls)

        all_feats = torch.cat(feats_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        torch.save(
            {
                "features": all_feats,
                "labels": all_labels,
                "classes": ds.classes,
                "domain": dom,
            },
            out_file,
        )
        saved[dom] = out_file
        print(f"Cached {dom}: {all_feats.shape} -> {out_file}")

    return saved


def load_cached_domain_stream(
    cache_dir: str | Path,
    domain_sequence: Sequence[str],
    seed: int = 42,
    normalize: bool = True,
) -> Tuple[List[DomainData], int]:
    """Load pre-extracted `.pt` domain files in sequence and standardize using source stats."""
    cache_path = Path(cache_dir)
    raw_domains = []
    num_classes = 0
    ref_classes: Optional[List[str]] = None

    for dom in domain_sequence:
        fpath = cache_path / f"{dom.replace(' ', '_')}.pt"
        if not fpath.exists():
            raise FileNotFoundError(f"Cached feature file missing: {fpath}")
        blob = torch.load(fpath, map_location="cpu")
        x = blob["features"].float()
        y = blob["labels"].long()
        classes = list(blob.get("classes", []))
        if ref_classes is None:
            ref_classes = classes
        elif classes and classes != ref_classes:
            raise ValueError(f"Class mapping of cached domain '{dom}' differs from the source domain.")
        num_classes = max(num_classes, len(classes), int(y.max().item()) + 1)
        raw_domains.append((dom, x, y))

    # standardize with the source mean/std only, so nothing about the targets leaks in
    if normalize:
        src_mean = raw_domains[0][1].mean(dim=0, keepdim=True)
        src_std = raw_domains[0][1].std(dim=0, keepdim=True).clamp_min(1e-5)
    else:
        src_mean = torch.zeros(1, raw_domains[0][1].shape[1])
        src_std = torch.ones(1, raw_domains[0][1].shape[1])

    stream: List[DomainData] = []
    for idx, (dom, x, y) in enumerate(raw_domains):
        x_norm = (x - src_mean) / src_std
        tr_i, va_i, te_i = stratified_split_indices(y.numpy(), seed=seed + idx)
        stream.append(
            DomainData(
                name=dom,
                train_x=x_norm[tr_i],
                train_y=y[tr_i],
                val_x=x_norm[va_i],
                val_y=y[va_i],
                test_x=x_norm[te_i],
                test_y=y[te_i],
            )
        )
    return stream, num_classes


def build_synthetic_visual_stream(
    num_classes: int = 12,
    feat_dim: int = 64,
    samples_per_domain: int = 720,
    seed: int = 42,
) -> Tuple[List[DomainData], int]:
    """Build the synthetic 4-domain stream used for quick CPU runs.

    Each later domain (D1_Style, D2_Illum, D3_Sensor) is a stronger rotation, per-channel
    scaling and shift of the class clusters, so a source-only model gets steadily worse.
    """
    rng = np.random.default_rng(seed)
    class_centers = rng.normal(0.0, 0.70, size=(num_classes, feat_dim)).astype(np.float32)

    domain_specs = [
        ("D0_Source", 0.00, 0.00, 0.85),
        ("D1_StyleShift", 2.20, 0.75, 0.90),
        ("D2_IllumShift", 3.60, 1.05, 0.95),
        ("D3_SensorShift", 5.00, 1.35, 1.00),
    ]

    # Fixed random skew-symmetric generator for smooth orthogonal domain rotation
    g = rng.normal(0.0, 1.0, size=(feat_dim, feat_dim))
    skew = 0.5 * (g - g.T) / np.sqrt(feat_dim)

    stream: List[DomainData] = []
    src_mean = None
    src_std = None

    for d_idx, (d_name, rot_angle, bias_scale, noise_std) in enumerate(domain_specs):
        # Orthogonal matrix via Cayley transform: (I - a*S)^-1 (I + a*S)
        eye = np.eye(feat_dim)
        rot = np.linalg.solve(eye - 0.5 * rot_angle * skew, eye + 0.5 * rot_angle * skew).astype(
            np.float32
        )
        style_bias = rng.normal(0.0, bias_scale, size=(1, feat_dim)).astype(np.float32)
        channel_scale = (1.0 + rng.uniform(-0.35, 0.35, size=(1, feat_dim))).astype(
            np.float32
        ) if d_idx > 0 else np.ones((1, feat_dim), dtype=np.float32)

        per_cls = samples_per_domain // num_classes
        xs, ys = [], []
        for c in range(num_classes):
            base = class_centers[c][None, :] + rng.normal(0.0, noise_std, size=(per_cls, feat_dim)).astype(
                np.float32
            )
            shifted = (base @ rot.T) * channel_scale + style_bias
            xs.append(shifted)
            ys.append(np.full(per_cls, c, dtype=np.int64))

        x_np = np.vstack(xs)
        y_np = np.concatenate(ys)
        x_t = torch.from_numpy(x_np)
        y_t = torch.from_numpy(y_np)

        if d_idx == 0:
            src_mean = x_t.mean(dim=0, keepdim=True)
            src_std = x_t.std(dim=0, keepdim=True).clamp_min(1e-5)

        x_t = (x_t - src_mean) / src_std
        tr_i, va_i, te_i = stratified_split_indices(y_np, seed=seed + 17 * d_idx)
        stream.append(
            DomainData(
                name=d_name,
                train_x=x_t[tr_i],
                train_y=y_t[tr_i],
                val_x=x_t[va_i],
                val_y=y_t[va_i],
                test_x=x_t[te_i],
                test_y=y_t[te_i],
            )
        )

    return stream, num_classes
