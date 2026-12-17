"""Gemma 4 on images and audio against transformers.

Both sides are tiny and randomly initialized, so nothing is downloaded: the transformers
model provides the config and the weights, and the converter under test loads them.
"""

import numpy as np
import pytest
from keras import ops

from tests.integration.test_embedding_gemma import (
    numpy,
    pad,
    randomize,
    state_dict,
)
from zeromodels.models.gemma4 import Gemma4ConditionalGenerate

PATCHES = 4 * 9  # room for 4 soft tokens per image


def patches(rng, grids):
    """Random patches for each (height, width) grid, padded to ``PATCHES``."""
    pixels = np.zeros((len(grids), PATCHES, 768), dtype="float32")
    positions = -np.ones((len(grids), PATCHES, 2), dtype="int32")
    for i, (h, w) in enumerate(grids):
        pixels[i, : h * w] = rng.random((h * w, 768))
        grid = np.meshgrid(np.arange(w), np.arange(h))
        positions[i, : h * w] = np.stack(grid, axis=-1).reshape(-1, 2)
    return pixels, positions, [h * w // 9 for h, w in grids]


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

IMAGE, AUDIO, VIDEO = 250, 251, 252

# The image grids of a batch, in patches. Room is 36 patches, so only (6, 6) fills it.
GRIDS = {
    "full": [(6, 6)],
    "padded": [(3, 6)],
    "mixed_sizes": [(3, 6), (6, 6), (3, 9), (9, 3)],
}

# The small checkpoints have Per-Layer Embeddings, the large ones attend
# bidirectionally inside an image.
TEXT = {
    "plain": {},
    "per_layer_embeddings": {
        "hidden_size_per_layer_input": 8,
        "vocab_size_per_layer_input": 256,
    },
    "bidirectional_vision": {"use_bidirectional_attention": "vision"},
}


AUDIO_CONFIG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "output_proj_dims": 40,
    "subsampling_conv_channels": [128, 4],
}


def convert(text, audio=None):
    """A tiny transformers Gemma 4 and the Keras model converted from it."""
    if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
        pytest.skip("this transformers version has no Gemma 4")
    config = transformers.Gemma4Config(
        text_config={
            "vocab_size": 256,
            "hidden_size": 48,
            "intermediate_size": 96,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 16,
            "sliding_window": 6,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "hidden_size_per_layer_input": 0,
            **text,
        },
        vision_config={
            "hidden_size": 48,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 3,
            "num_key_value_heads": 3,
            "head_dim": 16,
            "position_embedding_size": 32,
        },
        audio_config=audio,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        audio_token_id=AUDIO,
    )
    config._attn_implementation = "eager"
    reference = randomize(transformers.Gemma4ForConditionalGeneration(config))
    hf_config = config.to_dict()
    # Published checkpoints spell this out; to_dict() moves it into per_layer_config.
    hf_config["text_config"]["global_head_dim"] = 16
    model = Gemma4ConditionalGenerate(
        **Gemma4ConditionalGenerate.config_from_hf(hf_config)
    )
    Gemma4ConditionalGenerate.transfer_from_hf(model, state_dict(reference))
    return reference, model


@pytest.fixture(scope="module", params=list(TEXT))
def pair(request):
    return convert(TEXT[request.param])


def reference_logits(reference, ids, mask, pixels, positions, **media):
    ids = torch.tensor(ids).long()
    with torch.no_grad():
        return reference(
            input_ids=ids,
            attention_mask=torch.tensor(mask).long(),
            pixel_values=torch.tensor(pixels),
            image_position_ids=torch.tensor(positions).long(),
            mm_token_type_ids=(ids == IMAGE).long(),
            **{k: torch.tensor(v) for k, v in media.items()},
        ).logits.numpy()


def prompt(rng, tokens):
    """Text, then every image followed by more text."""
    out = list(rng.integers(3, 200, 3))
    for n in tokens:
        out += [IMAGE] * n + list(rng.integers(3, 200, 2))
    return out


@pytest.mark.parametrize("grids", list(GRIDS))
def test_forward_matches_transformers(pair, grids):
    reference, model = pair
    rng = np.random.default_rng(0)
    pixels, positions, tokens = patches(rng, GRIDS[grids])
    # One sequence holds the first image, the other one the rest.
    sequences = [prompt(rng, tokens[:1]), prompt(rng, tokens[1:])]
    ids, mask = pad(sequences)
    expected = reference_logits(reference, ids, mask, pixels, positions)
    actual = model(
        {
            "input_ids": ids,
            "attention_mask": mask,
            "pixel_values": pixels,
            "pixel_position_ids": positions,
        },
        training=False,
    )["logits"]
    weights = mask[..., None]
    np.testing.assert_allclose(numpy(actual) * weights, expected * weights, atol=2e-4)


@pytest.mark.parametrize("grids", list(GRIDS))
def test_generate_prefill_matches_transformers(pair, grids):
    reference, model = pair
    rng = np.random.default_rng(0)
    pixels, positions, tokens = patches(rng, GRIDS[grids])
    ids, mask = pad([prompt(rng, tokens)])
    expected = reference_logits(reference, ids, mask, pixels, positions)
    _, logits = model.build_cache(
        ops.convert_to_tensor(ids),
        ops.convert_to_tensor(mask),
        ids.shape[1] + 4,
        pixel_values=pixels,
        pixel_position_ids=positions,
    )
    np.testing.assert_allclose(numpy(logits), expected[:, -1], atol=2e-4)


def test_images_and_audio_match_transformers():
    reference, model = convert(TEXT["per_layer_embeddings"], AUDIO_CONFIG)
    rng = np.random.default_rng(0)
    pixels, positions, tokens = patches(rng, GRIDS["padded"])
    audio_mask = np.ones((2, 64), dtype=bool)
    audio_mask[1, 37:] = False
    audio = {
        "input_features": rng.normal(size=(2, 64, 128)).astype("float32"),
        "input_features_mask": audio_mask,
    }
    clips = [[AUDIO] * int(m[::4].sum()) for m in audio_mask]
    ids, mask = pad([prompt(rng, tokens) + clips[0] + [5], [7] + clips[1] + [9]])
    expected = reference_logits(reference, ids, mask, pixels, positions, **audio)
    actual = model(
        {
            "input_ids": ids,
            "attention_mask": mask,
            "pixel_values": pixels,
            "pixel_position_ids": positions,
            **audio,
        },
        training=False,
    )["logits"]
    weights = mask[..., None]
    np.testing.assert_allclose(numpy(actual) * weights, expected * weights, atol=2e-4)
