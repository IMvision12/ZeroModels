"""Center-cropping always gives the crop size: smaller images are padded with black."""

import importlib

import keras
import numpy as np
import pytest

CROP = 224
PROCESSORS = [
    ("convnext", "ConvNeXtImageProcessor"),  # the shared BaseImageProcessor.call
    ("beit", "BeitImageProcessor"),
    ("clip", "CLIPImageProcessor"),
    ("dino_v2", "DinoV2ImageProcessor"),
]


@pytest.mark.parametrize("data_format", ["channels_last", "channels_first"])
@pytest.mark.parametrize("family, name", PROCESSORS)
def test_center_crop_pads_small_images(family, name, data_format):
    cls = getattr(importlib.import_module(f"zeromodels.models.{family}"), name)
    processor = cls(do_resize=False, do_center_crop=True, data_format=data_format)

    def run(image):
        out = processor(image)
        out = keras.ops.convert_to_numpy(
            out["pixel_values"] if isinstance(out, dict) else out
        )
        if data_format == "channels_first":
            out = out.transpose(0, 2, 3, 1)
        assert out.shape == (1, CROP, CROP, 3)
        return out[0]

    rng = np.random.default_rng(0)
    for height, width in ((200, 200), (300, 100), (101, 350), (400, 300)):
        image = rng.integers(0, 256, (height, width, 3), dtype="uint8")
        # Pad (extra pixel first) then crop by hand: that image needs no padding.
        pad_h, pad_w = max(CROP - height, 0), max(CROP - width, 0)
        padded = np.pad(
            image,
            (
                ((pad_h + 1) // 2, pad_h // 2),
                ((pad_w + 1) // 2, pad_w // 2),
                (0, 0),
            ),
        )
        top, left = (padded.shape[0] - CROP) // 2, (padded.shape[1] - CROP) // 2
        exact = padded[top : top + CROP, left : left + CROP]
        np.testing.assert_allclose(run(image), run(exact), atol=1e-5)


def test_dino_resnet_crop_pads_small_images():
    from zeromodels.models.dino import DinoImageProcessor

    processor = DinoImageProcessor()
    size = processor.image_resolution
    image = keras.ops.ones((size - 24, size + 10, 3))
    out = keras.ops.convert_to_numpy(processor.center_crop(image))
    assert out.shape == (size, size, 3)
    assert out[:12].max() == 0 and out[-12:].max() == 0 and out[12:-12].min() == 1
