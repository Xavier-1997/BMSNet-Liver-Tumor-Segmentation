from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib


def window_ct(volume, center=50.0, width=400.0):
    low, high = center - width / 2.0, center + width / 2.0
    volume = np.clip(volume, low, high)
    return ((volume - low) / max(width, 1.0)).astype(np.float32)


class LiTSSliceDataset(Dataset):
    """Loads paired 3D NIfTI volumes and exposes axial 2D slices.

    Expected layout:
      data_root/
        images/volume-0.nii.gz
        labels/segmentation-0.nii.gz

    Label value 2 is treated as tumor; all other values are background.
    Change tumor_label if your annotation convention differs.
    """
    def __init__(self, data_root, split="train", val_fraction=0.2,
                 seed=42, image_dir="images", label_dir="labels",
                 tumor_label=2, center=50, width=400,
                 augment=False, min_tumor_pixels=0):
        self.root = Path(data_root)
        self.image_dir = self.root / image_dir
        self.label_dir = self.root / label_dir
        self.tumor_label = tumor_label
        self.center, self.width = center, width
        self.augment = augment
        pairs = []
        for image_path in sorted(self.image_dir.glob("*.nii*")):
            candidates = [
                self.label_dir / image_path.name.replace("volume", "segmentation"),
                self.label_dir / image_path.name,
            ]
            label_path = next((p for p in candidates if p.exists()), None)
            if label_path is not None:
                pairs.append((image_path, label_path))
        if not pairs:
            raise FileNotFoundError(
                f"No paired NIfTI files found in {self.image_dir} and {self.label_dir}"
            )
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(pairs)).tolist()
        n_val = max(1, round(len(pairs) * val_fraction))
        val_ids = set(order[:n_val])
        selected = [p for i, p in enumerate(pairs)
                    if (i in val_ids) == (split == "val")]
        self.samples = []
        for ip, lp in selected:
            img = np.asarray(nib.load(str(ip)).dataobj, dtype=np.float32)
            lab = np.asarray(nib.load(str(lp)).dataobj)
            if img.shape != lab.shape:
                raise ValueError(f"Shape mismatch: {ip.name}: {img.shape} vs {lab.shape}")
            img = window_ct(img, center, width)
            mask = (lab == tumor_label).astype(np.float32)
            # Axial slices: for standard LiTS NIfTI this is the last dimension.
            for z in range(img.shape[2]):
                if int(mask[:, :, z].sum()) >= min_tumor_pixels:
                    self.samples.append((img[:, :, z], mask[:, :, z], ip.name, z))
        if not self.samples:
            raise RuntimeError(f"No slices found for split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, mask, _, _ = self.samples[idx]
        image = torch.from_numpy(np.ascontiguousarray(image[None]))
        mask = torch.from_numpy(np.ascontiguousarray(mask[None]))
        if self.augment:
            if torch.rand(()) < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if torch.rand(()) < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)
            k = int(torch.randint(0, 4, ()).item())
            image, mask = torch.rot90(image, k, (-2, -1)), torch.rot90(mask, k, (-2, -1))
        return image.float(), mask.float()
