"""Figures. """

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def show_slices(images: np.ndarray, titles=None, n: int = 8) -> plt.Figure:
    """Une rangée de coupes (``vmin=0, vmax=1`` pour comparer les intensités)."""
    raise NotImplementedError

