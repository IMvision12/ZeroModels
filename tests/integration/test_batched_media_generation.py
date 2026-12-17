"""A batched multimodal prompt generates what it generates on its own.

Media inputs are stored per image, per tile or per patch, never per prompt, so a batch
of prompts of different lengths has to hand each prompt exactly its own media.
"""

import keras
import numpy as np
import pytest
from keras import ops

from tests.base.model_test_registry import MODEL_TEST_CONFIGS, import_model_class
from zeromodels.base import BaseGeneration

GRIDS = [(1, 4, 4), (1, 4, 8), (1, 8, 4), (1, 4, 4)]
_MOE = MODEL_TEST_CONFIGS["Qwen3_5MoeConditionalGenerate"]["init_kwargs"]
_UNIFIED = MODEL_TEST_CONFIGS["Gemma4UnifiedConditionalGenerate"]
# Generators the registry only has without their towers, or not at all.
CONFIGS = {
    **MODEL_TEST_CONFIGS,
    "Qwen3_5ConditionalGenerate": {
        "module": "zeromodels.models.qwen3_5",
        "model_cls": "Qwen3_5ConditionalGenerate",
        "init_kwargs": {
            k: v
            for k, v in _MOE.items()
            if "expert" not in k and k not in ("moe_mlp_dim", "shared_mlp_dim")
        },
    },
    "Gemma4UnifiedConditionalGenerate_towers": {
        **_UNIFIED,
        "init_kwargs": {
            **_UNIFIED["init_kwargs"],
            "vision_config": {
                "patch_size": 4,
                "pooling_kernel_size": 1,
                "mm_embed_dim": 32,
                "mm_posemb_size": 16,
                "output_proj_dims": 32,
            },
            "audio_config": {"audio_embed_dim": 16, "output_proj_dims": 16},
            "image_token_id": 120,
            "audio_token_id": 121,
            "video_token_id": 122,
        },
    },
}
IMAGE_TOWERS = {
    "DeepseekVLConditionalGenerate": ("pixel_values",),
    "DeepseekVLHybridConditionalGenerate": ("pixel_values", "high_res_pixel_values"),
    "Gemma3ConditionalGenerate": ("pixel_values",),
    "InternVLConditionalGenerate": ("pixel_values",),
    "JanusConditionalGenerate": ("pixel_values",),
}
CASES = [
    *((name, "images") for name in IMAGE_TOWERS),
    ("Mistral3ConditionalGenerate", "image_sizes"),
    ("Glm4vConditionalGenerate", "image_grids"),
    ("Glm4vMoeConditionalGenerate", "image_grids"),
    ("Gemma4ConditionalGenerate_vision_audio", "gemma4_images"),
    ("Gemma4ConditionalGenerate_vision_audio", "gemma4_audio"),
    ("Gemma4UnifiedConditionalGenerate_towers", "unified_images"),
    ("Gemma4UnifiedConditionalGenerate_towers", "unified_audio"),
    ("Gemma3nConditionalGenerate_audio", "gemma3n_audio"),
    ("GraniteSpeechConditionalGenerate", "granite_audio"),
    *(
        (name, kind)
        for name in (
            "KimiK25ConditionalGenerate",
            "MiniMaxM3VLConditionalGenerate",
            "Qwen2VLConditionalGenerate",
            "Qwen2_5VLConditionalGenerate",
            "Qwen3VLConditionalGenerate",
            "Qwen3VLMoeConditionalGenerate",
            "Qwen3_5ConditionalGenerate",
            "Qwen3_5MoeConditionalGenerate",
        )
        for kind in ("image_grids", "video_grids")
    ),
]


def _build(name):
    keras.utils.clear_session()
    keras.utils.set_random_seed(0)
    config = CONFIGS[name]
    kwargs = dict(config["init_kwargs"])
    if name.startswith("Qwen"):
        # The default is outside of the tiny vocabulary.
        kwargs["video_token_id"] = 3
    model = import_model_class(config)(**kwargs)
    if hasattr(model, "build_for_transfer") and not model.built:
        model.build_for_transfer()
    rng = np.random.default_rng(0)
    # Several projectors start at zero, which would hide the media.
    for w in model.trainable_weights:
        if len(w.shape) > 1:
            scale = 0.5 / np.sqrt(w.shape[-1])
            w.assign((rng.standard_normal(w.shape) * scale).astype("float32"))
    return model


def _input_shape(model, name):
    return next(tuple(i.shape) for i in model.inputs if i.name.split(":")[0] == name)


def _media_items(model, kind):
    """Four different images / clips, each ``(inputs with a leading axis, tokens)``."""
    rng = np.random.default_rng(1)

    def noise(*shape):
        return rng.standard_normal(shape).astype("float32")

    items = []
    if kind == "images":
        for _ in GRIDS:
            media = {
                key: noise(1, *_input_shape(model, key)[1:])
                for key in ("pixel_values", "high_res_pixel_values")
                if any(i.name.split(":")[0] == key for i in model.inputs)
            }
            features = model.get_image_features(
                *(ops.convert_to_tensor(v) for v in media.values())
            )
            size = int(np.prod(features.shape))
            items.append((media, size // int(features.shape[-1])))
    elif kind == "image_sizes":
        for height, width in ((64, 64), (32, 64), (64, 32), (32, 32)):
            pixels = np.zeros((1, 64, 64, 3), "float32")
            pixels[:, :height, :width] = noise(1, height, width, 3)
            sizes = np.array([[height, width]], "int32")
            media = {"pixel_values": pixels, "image_sizes": sizes}
            items.append((media, height * width // 32**2))
    elif kind in ("image_grids", "video_grids"):
        video = kind == "video_grids"
        pixels_key = "pixel_values_videos" if video else "pixel_values"
        grid_key = "video_grid_thw" if video else "image_grid_thw"
        shape = _input_shape(model, pixels_key)[1:]
        pooled = video and type(model).__name__.startswith("Kimi")
        for t, h, w in GRIDS:
            t = 2 if pooled and h == 8 else t
            media = {
                pixels_key: noise(t * h * w, *shape),
                grid_key: np.array([[t, h, w]], "int32"),
            }
            # Kimi averages a clip over its frames.
            items.append((media, h * w // 4 if pooled else t * h * w // 4))
    elif kind == "gemma4_images":
        for height in (6, 3, 3, 6):
            positions = np.full((1, 36, 2), -1, "int32")
            grid = np.meshgrid(np.arange(6), np.arange(height))
            positions[0, : height * 6] = np.stack(grid, axis=-1).reshape(-1, 2)
            pixels = np.zeros((1, 36, 48), "float32")
            pixels[0, : height * 6] = rng.random((height * 6, 48))
            media = {"pixel_values": pixels, "pixel_position_ids": positions}
            items.append((media, height * 6 // 9))
    elif kind == "unified_images":
        for tokens in (6, 4, 2, 5):
            positions = np.full((1, 6, 2), -1, "int32")
            positions[0, :tokens] = [[i % 3, i // 3] for i in range(tokens)]
            pixels = noise(1, 6, model.patch_dim)
            media = {"pixel_values": pixels, "pixel_position_ids": positions}
            items.append((media, tokens))
    elif kind in ("gemma4_audio", "gemma3n_audio"):
        # 29 and 17 do not divide by the 4x subsampling.
        for frames in (64, 29, 17, 48):
            mask = np.arange(64)[None] < frames
            media = {"input_features": noise(1, 64, 128), "input_features_mask": mask}
            tokens = 6 if kind == "gemma3n_audio" else -(-frames // 4)
            items.append((media, tokens))
    else:
        for tokens in (6, 4, 2, 5):
            mask = np.arange(6)[None] < tokens
            shape = (6, model.audio_dim) if kind == "unified_audio" else (30, 160)
            media = {"input_features": noise(1, *shape), "input_features_mask": mask}
            items.append((media, tokens))
    return items


def _token_id(model, kind):
    stream = (
        next(s for s in ("video", "audio") if s in kind)
        if ("video" in kind or "audio" in kind)
        else "image"
    )
    return getattr(model, f"{stream}_token_id")


def _collate(items):
    return {
        key: np.concatenate([media[key] for media, _ in items]) for key in items[0][0]
    }


def _generate(model, rows, media_items, left_pad=False):
    """Generated ids, and the first-step logits of every prefilled row in call order."""
    width = max(map(len, rows))
    ids = np.zeros((len(rows), width), "int32")
    mask = np.zeros_like(ids)
    for i, row in enumerate(rows):
        span = slice(width - len(row), width) if left_pad else slice(0, len(row))
        ids[i, span], mask[i, span] = row, 1
    media = _collate(media_items) if media_items else {}
    prefills = []
    build_cache = type(model).build_cache

    def record(*args, **kwargs):
        cache, logits = build_cache(model, *args, **kwargs)
        if kwargs:
            prefills.extend(ops.convert_to_numpy(logits))
        return cache, logits

    model.build_cache = record
    try:
        out = model.generate(ids, attention_mask=mask, max_new_tokens=3, **media)
    finally:
        del model.build_cache
    return ops.convert_to_numpy(out), prefills


def test_every_multimodal_generator_is_covered():
    covered = {name for name, _ in CASES}
    covered_classes = {CONFIGS[name]["model_cls"] for name in covered}
    for name, config in MODEL_TEST_CONFIGS.items():
        cls = import_model_class(config)
        if not issubclass(cls, BaseGeneration) or not config.get("multimodal_vlm"):
            continue
        assert config["model_cls"] in covered_classes, name


@pytest.mark.parametrize("left_pad", [False, True], ids=["right_pad", "left_pad"])
@pytest.mark.parametrize("name, kind", CASES)
def test_batch_matches_single_prompts(name, kind, left_pad):
    original = keras.config.image_data_format()
    keras.config.set_image_data_format("channels_last")
    try:
        model = _build(name)
        items = _media_items(model, kind)
        token = _token_id(model, kind)
        # One image, two images, none, one image: four lengths, the last as long as
        # the second when their token counts allow it.
        owned = [[0], [1, 2], [], [3]]
        rows = []
        for i, owns in enumerate(owned):
            row = [5, 8]
            for item in owns:
                row += [token] * items[item][1] + [7]
            rows.append(row + [9, 11, 12, 13][: i + 1])
        rows[3] += [14] * (len(rows[1]) - len(rows[3]))

        batch_ids, batch_logits = _generate(model, rows, items, left_pad)
        single_ids, single_logits = [], {}
        for i, owns in enumerate(owned):
            ids, logits = _generate(model, [rows[i]], [items[j] for j in owns])
            single_ids.append(ids[0])
            if owns:
                single_logits[i] = logits[0]
        np.testing.assert_array_equal(batch_ids, np.stack(single_ids))
        # Prompts run in groups of equal length; one without media may share a group.
        groups = {len(rows[i]) for i in single_logits}
        order = sorted(
            (i for i in range(len(rows)) if len(rows[i]) in groups),
            key=lambda i: (len(rows[i]), i),
        )
        assert len(batch_logits) == len(order)
        for got, i in zip(batch_logits, order):
            if i not in single_logits:
                continue
            np.testing.assert_allclose(
                got, single_logits[i], atol=2e-5, err_msg=f"prompt {i}"
            )

        # The media reach the output, so a wrong image could not go unnoticed.
        _, swapped = _generate(model, [rows[0]], [_perturbed(items[0])])
        assert np.abs(swapped[0] - single_logits[0]).max() > 5e-4
    finally:
        keras.config.set_image_data_format(original)


def _perturbed(item):
    media, tokens = item
    return {
        key: -value if value.dtype == np.float32 else value
        for key, value in media.items()
    }, tokens


@pytest.mark.parametrize("extra", [-1, 1])
def test_media_that_do_not_fit_the_prompts_are_refused(extra):
    original = keras.config.image_data_format()
    keras.config.set_image_data_format("channels_last")
    try:
        model = _build("Qwen2VLConditionalGenerate")
        items = _media_items(model, "image_grids")
        token = model.image_token_id
        rows = [
            [5, *[token] * (items[0][1] + extra), 7],
            [5, *[token] * items[1][1], 7, 9],
        ]
        with pytest.raises(ValueError, match="placeholder"):
            _generate(model, rows, items[:2])
    finally:
        keras.config.set_image_data_format(original)
