"""Layers whose weights depend on the patch grid and are resized when loaded.

A model built for another ``image_size`` has a different number of patches, so the
weights tied to the grid have another shape than the checkpoint's. These layers
resample them in ``load_own_variables``; weights of matching shape load untouched.
"""

import warnings

import keras
import numpy as np
from keras import layers, ops


def resample_matrix(in_size, out_size, method="bilinear", antialias=False):
    """``(out_size, in_size)`` matrix resampling a 1D signal with half-pixel centers.

    Equal to ``torch.nn.functional.interpolate(align_corners=False)`` for
    ``"bilinear"`` and ``"bicubic"`` (``a = -0.75``) on every backend, unlike
    ``ops.image.resize``, whose bicubic differs between them. ``antialias`` widens
    the bilinear kernel when downsampling, so every input contributes.
    """
    if method not in ("bilinear", "bicubic"):
        raise ValueError(f"Unknown resampling method: {method!r}")
    if antialias and method != "bilinear":
        raise ValueError("antialias is only supported for 'bilinear'.")
    scale = in_size / out_size
    width = max(scale, 1.0) if antialias else 1.0
    radius = int(np.ceil(width * (2 if method == "bicubic" else 1)))
    center = (np.arange(out_size) + 0.5) * scale - 0.5
    start = np.floor(center).astype("int64")
    matrix = np.zeros((out_size, in_size), dtype="float64")
    rows = np.arange(out_size)
    for offset in range(1 - radius, radius + 1):
        d = np.abs(center - (start + offset)) / width
        if method == "bilinear":
            tap = np.maximum(1.0 - d, 0.0)
        else:
            a = -0.75
            near = ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0
            far = ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a
            tap = np.where(d <= 1.0, near, np.where(d < 2.0, far, 0.0))
        index = start + offset
        if antialias:
            # Out-of-range taps are dropped and the rest renormalized.
            tap = np.where((index >= 0) & (index < in_size), tap, 0.0)
        np.add.at(matrix, (rows, np.clip(index, 0, in_size - 1)), tap)
    return matrix / matrix.sum(axis=1, keepdims=True)


def resample_grid(values, out_size, method="bilinear", antialias=False):
    """Resample ``(H, W, C)`` to ``(*out_size, C)``."""
    rows = resample_matrix(values.shape[0], out_size[0], method, antialias)
    cols = resample_matrix(values.shape[1], out_size[1], method, antialias)
    out = np.einsum("hi,wj,ijc->hwc", rows, cols, values, optimize=True)
    return out.astype("float32")


def square_side(count, what):
    """Side of the square grid of ``count`` cells; checkpoints do not store it."""
    side = int(round(count**0.5))
    if side * side != count:
        raise ValueError(
            f"Cannot resize {what}: {count} positions do not form a square grid."
        )
    return side


def stored_array(store, key):
    """A saved weight as a float32 numpy array, whatever dtype it was saved in."""
    return ops.convert_to_numpy(ops.cast(store[key], "float32"))


@keras.saving.register_keras_serializable(package="zeromodels")
class GridPositionEmbedding(layers.Embedding):
    """``Embedding`` of a square grid of patch positions, resized when loaded.

    Uses the bicubic resampling ViT-style models apply to run at another resolution
    (``interpolate_pos_encoding`` in transformers).
    """

    def load_own_variables(self, store):
        source, dim = store["0"].shape
        if not self.built or source == self.input_dim or dim != self.output_dim:
            super().load_own_variables(store)
            return
        src = square_side(source, self.name)
        dst = square_side(self.input_dim, self.name)
        grid = stored_array(store, "0").reshape(src, src, dim)
        resized = resample_grid(grid, (dst, dst), "bicubic")
        self._embeddings.assign(resized.reshape(dst * dst, dim))


@keras.saving.register_keras_serializable(package="zeromodels", name="PatchMixingDense")
class PatchMixingDense(layers.Dense):
    """``Dense`` over the patch axis of an MLP-Mixer style model, resized when loaded.

    Its weights connect individual patches, so they only fit one grid. For another
    grid they are rewritten to do what the trained layer did: average the patches
    down (or interpolate them up) to the trained grid, mix, and interpolate the
    result back. This is an approximation, so loading warns about it.

    Args:
        units: Output size.
        grid: ``(height, width)`` of the patch grid this layer is built for. The
            grid of the loaded weights is taken to be square.
        patch_axes: Which side of the kernel is the patch axis: ``"input"``,
            ``"output"`` or ``"both"``.
    """

    def __init__(self, units, grid=None, patch_axes="both", **kwargs):
        super().__init__(units, **kwargs)
        if patch_axes not in ("input", "output", "both"):
            raise ValueError(
                f"patch_axes must be 'input', 'output' or 'both', got {patch_axes!r}"
            )
        self.grid = tuple(grid) if grid is not None else None
        self.patch_axes = patch_axes

    def load_own_variables(self, store):
        if not self.built or self.grid is None:
            super().load_own_variables(store)
            return
        source, target = tuple(store["0"].shape), tuple(self._kernel.shape)
        resize_in = self.patch_axes != "output" and source[0] != target[0]
        resize_out = self.patch_axes != "input" and source[1] != target[1]
        fits = (resize_in or source[0] == target[0]) and (
            resize_out or source[1] == target[1]
        )
        if not fits or not (resize_in or resize_out):
            super().load_own_variables(store)
            return

        grid_h, grid_w = self.grid
        kernel = stored_array(store, "0")
        bias = stored_array(store, "1") if self.use_bias else None
        if resize_in:
            src = square_side(source[0], self.name)
            # New patches -> trained grid, applied to the input.
            rows = resample_matrix(grid_h, src, antialias=True)
            cols = resample_matrix(grid_w, src, antialias=True)
            kernel = np.einsum(
                "ih,jw,ijc->hwc",
                rows,
                cols,
                kernel.reshape(src, src, -1),
                optimize=True,
            ).reshape(grid_h * grid_w, -1)
        if resize_out:
            src = square_side(source[1], self.name)
            # Trained grid -> new patches, applied to the output.
            kernel = resample_grid(
                kernel.T.reshape(src, src, -1), self.grid, antialias=True
            )
            kernel = kernel.reshape(grid_h * grid_w, -1).T
            if bias is not None:
                bias = resample_grid(
                    bias.reshape(src, src, 1), self.grid, antialias=True
                ).reshape(-1)
        self._kernel.assign(kernel.astype("float32"))
        if bias is not None:
            self.bias.assign(bias)
        warnings.warn(
            "Token-mixing weights were resized to another image size. They are tied "
            "to the patch grid they were trained on, so this is an approximation: "
            "expect lower accuracy until the model is fine-tuned at this size.",
            stacklevel=2,
        )

    def get_config(self):
        config = super().get_config()
        config.update({"grid": self.grid, "patch_axes": self.patch_axes})
        return config


# Keras names saved weights after the class, so this keeps the "dense" paths that
# existing checkpoints use.
PatchMixingDense.__name__ = "Dense"
