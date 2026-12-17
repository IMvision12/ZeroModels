"""Qwen3-VL and Qwen3.5 processors use the official image settings however they are built.

The released Qwen3-VL repos' ``zm_preprocessor.json`` holds Qwen2-VL's patch size and limits.
"""

import numpy as np
import pytest
from PIL import Image

from zeromodels.conversion import zm_config
from zeromodels.models.qwen3_5 import Qwen3_5Processor
from zeromodels.models.qwen3_5_moe import Qwen3_5MoeProcessor
from zeromodels.models.qwen3_vl import Qwen3VLProcessor
from zeromodels.models.qwen3_vl_moe import Qwen3VLMoeProcessor

OFFICIAL = {
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "min_pixels": 65536,
    "max_pixels": 16777216,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}
SAVED = {**OFFICIAL, "patch_size": 14, "min_pixels": 3136, "max_pixels": 1003520}


class _Tokenizer:
    image_token = "<|image_pad|>"

    @classmethod
    def from_weights(cls, repo_id):
        return cls()

    def encode(self, text):
        return [1] * text.count(self.image_token)

    def get_config(self):
        return {}


@pytest.fixture(
    params=[
        Qwen3VLProcessor,
        Qwen3VLMoeProcessor,
        Qwen3_5Processor,
        Qwen3_5MoeProcessor,
    ]
)
def processor_cls(request, monkeypatch):
    monkeypatch.setattr(zm_config, "load_zm_preprocessor", lambda repo_id: SAVED)
    monkeypatch.setattr(request.param, "TOKENIZER_CLS", _Tokenizer)
    return request.param


def _encode(processor, height, width):
    image = Image.fromarray(np.full((height, width, 3), 255, "uint8"))
    out = processor(text=_Tokenizer.image_token, images=[image])
    return {k: np.asarray(v) for k, v in out.items()}


@pytest.mark.parametrize("from_repo", [True, False])
def test_official_image_settings(processor_cls, from_repo):
    if from_repo:
        processor = processor_cls.from_weights("zeromodels/some-repo")
    else:
        processor = processor_cls(tokenizer=_Tokenizer())
    for name, value in OFFICIAL.items():
        got = getattr(processor.image_processor, name)
        np.testing.assert_array_equal(got, value, err_msg=name)

    # 2 megapixels are kept, and white becomes 1.
    out = _encode(processor, 1024, 2048)
    assert out["image_grid_thw"].tolist() == [[1, 64, 128]]
    assert out["pixel_values"].shape == (64 * 128, 3 * 2 * 16 * 16)
    assert out["input_ids"].shape == (1, 32 * 64)
    np.testing.assert_allclose(out["pixel_values"], 1.0)
    # A tiny image is enlarged.
    assert _encode(processor, 64, 64)["image_grid_thw"].tolist() == [[1, 16, 16]]


def test_image_size_limit_can_be_lowered(processor_cls):
    processor = processor_cls.from_weights("zeromodels/repo", max_pixels=512 * 512)
    grid = _encode(processor, 1024, 1024)["image_grid_thw"]
    assert grid.tolist() == [[1, 32, 32]]
    assert processor.get_config()["max_pixels"] == 512 * 512
