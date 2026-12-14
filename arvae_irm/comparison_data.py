"""Fixed subject splits; no resizing, augmentation or split regeneration."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(f)


def _digest(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


class ComparisonDataset(Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.data = {k: f[k] for k in ('images', 'labels', 'attrs', 'attr_names', 'subject')}
        x = self.data['images']
        if x.ndim != 3 or x.shape[1] != x.shape[2] or x.shape[1] % 16:
            raise ValueError('Images must be square (N,H,W), size divisible by 16')
        if x.dtype == np.uint8:
            x = x.astype(np.float32) / 255
        else:
            x = x.astype(np.float32)
        if not len(x) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError('Expected nonempty finite images in [0,1]')
        attrs = self.data['attrs']
        if (attrs.ndim != 2 or len(attrs) != len(x) or
                attrs.shape[1] != len(self.data['attr_names']) or not np.isfinite(attrs).all()):
            raise ValueError('Expected finite attributes (N,K) matching attr_names')
        if self.data['subject'].shape != (len(x),):
            raise ValueError('Expected one subject identifier per image')
        labels = self.data['labels']
        if labels.shape != x.shape:
            raise ValueError('labels/images shape mismatch')
        # SynthSeg: exclude background and extra-cerebral CSF (24); keep ventricles.
        self.mask = (labels != 0) & (labels != 24)
        if not self.mask.reshape(len(x), -1).any(1).all():
            raise ValueError('Empty brain mask: fix segmentation before evaluation')
        self.images = x

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {'image': torch.from_numpy(self.images[i, None]),
                'mask': torch.from_numpy(self.mask[i, None])}


def read_data(root, *, check_test=True):
    root = Path(root)
    datasets = {s: ComparisonDataset(root / f'{s}.npz') for s in ('train', 'val')}
    subjects = {s: set(d.data['subject'].tolist()) for s, d in datasets.items()}
    if check_test and (root / 'test.npz').exists():
        with np.load(root / 'test.npz', allow_pickle=False) as f:
            subjects['test'] = set(f['subject'].tolist())
    for a in subjects:
        for b in subjects:
            if a < b and subjects[a] & subjects[b]:
                raise ValueError(f'Subject leakage: {a}/{b}')
    if datasets['train'].images.shape[1:] != datasets['val'].images.shape[1:]:
        raise ValueError('Train/val image sizes differ')
    if not np.array_equal(datasets['train'].data['attr_names'], datasets['val'].data['attr_names']):
        raise ValueError('Train/val attribute names differ')
    hashes = {s: sha256(root / f'{s}.npz') for s in subjects}
    return datasets, hashes
