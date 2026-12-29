"""Text generation with a cache matches the full forward pass, at any output length,
and a padded batch generates what each prompt generates alone."""

import keras
import numpy as np
import pytest
from keras import ops

from tests.base.model_test_registry import MODEL_TEST_CONFIGS, import_model_class
from zeromodels.base import BaseGeneration


def _is_text_generator(name):
    config = MODEL_TEST_CONFIGS[name]
    cls = import_model_class(config)
    return (
        issubclass(cls, BaseGeneration)
        and "generate" not in vars(cls)
        and config.get("input_factory") == "causal_lm_input"
        and config["init_kwargs"].get("vision_config") is None
    )


TEXT_GENERATORS = [name for name in MODEL_TEST_CONFIGS if _is_text_generator(name)]
_V4_ATTENTION = (
    "sliding_attention",
    "compressed_sparse_attention",
    "heavily_compressed_attention",
)


def _build(name, **overrides):
    keras.utils.clear_session()
    keras.utils.set_random_seed(0)
    config = MODEL_TEST_CONFIGS[name]
    model = import_model_class(config)(**{**config["init_kwargs"], **overrides})
    if hasattr(model, "build_for_transfer") and not model.built:
        model.build_for_transfer()
    rng = np.random.default_rng(0)
    for w in model.trainable_weights:
        if len(w.shape) > 1:
            scale = 0.5 / np.sqrt(w.shape[-1])
            w.assign((rng.standard_normal(w.shape) * scale).astype("float32"))
    return model


def _check(model, batch, prompt_len, total):
    prompt = np.random.default_rng(1).integers(5, 100, (batch, prompt_len))
    prompt = prompt.astype("int32")
    # No stop token, so that every position is generated.
    out = model.generate(prompt, max_new_tokens=total - prompt_len, eos_token_id=-1)
    ids = np.concatenate([prompt, ops.convert_to_numpy(out)], axis=1).astype("int32")
    assert ids.shape == (batch, total)

    full = model({"input_ids": ids, "attention_mask": np.ones_like(ids)})
    full = ops.convert_to_numpy(full["logits"])
    cache, logits = model.build_cache(
        ops.convert_to_tensor(prompt), ops.ones(prompt.shape, "int32"), total
    )
    steps = [ops.convert_to_numpy(logits)]
    for t in range(prompt_len, total):
        logits, cache = model.call_with_cache(
            ops.convert_to_tensor(ids[:, t : t + 1]), cache, ops.convert_to_tensor(t)
        )
        steps.append(ops.convert_to_numpy(logits).reshape(batch, -1))
    np.testing.assert_allclose(
        np.stack(steps, axis=1), full[:, prompt_len - 1 :], atol=1e-3
    )
    # Each generated token is the best one, up to rounding.
    scores = full[:, prompt_len - 1 : -1]
    chosen = np.take_along_axis(scores, ids[:, prompt_len:, None], axis=-1)[..., 0]
    np.testing.assert_allclose(chosen, scores.max(axis=-1), atol=1e-3)


@pytest.mark.parametrize("name", TEXT_GENERATORS)
def test_short_generation_matches_forward(name):
    model = _build(name)
    for batch, prompt_len, total in ((1, 1, 3), (2, 5, 12)):
        _check(model, batch, prompt_len, total)


@pytest.mark.parametrize("name", TEXT_GENERATORS)
def test_padded_batch_matches_single_prompts(name):
    model = _build(name)
    # Three lengths, two prompts sharing one.
    prompts = [[5, 8, 9, 11, 12, 13, 14], [6, 7], [20, 21, 22, 23], [30, 31, 32, 33]]
    alone = [
        ops.convert_to_numpy(
            model.generate(np.array([p], "int32"), max_new_tokens=4, eos_token_id=-1)
        )[0]
        for p in prompts
    ]
    width = max(map(len, prompts))
    for side in ("right", "left"):
        ids = np.zeros((len(prompts), width), "int32")
        mask = np.zeros_like(ids)
        for i, p in enumerate(prompts):
            span = slice(width - len(p), width) if side == "left" else slice(len(p))
            ids[i, span], mask[i, span] = p, 1
        out = model.generate(
            ids, attention_mask=mask, max_new_tokens=4, eos_token_id=-1
        )
        np.testing.assert_array_equal(
            ops.convert_to_numpy(out), np.stack(alone), err_msg=f"{side} padding"
        )


def test_t5_without_an_attention_mask():
    """The same as a mask of ones."""
    model = _build("T5ConditionalGenerate")
    prompt = np.array([[5, 8, 9, 11], [6, 7, 20, 21]], "int32")
    ones, start = np.ones_like(prompt), np.array([[0, 3, 4], [0, 9, 2]], "int32")
    full = model(
        {"input_ids": prompt, "attention_mask": ones, "decoder_input_ids": start}
    )
    np.testing.assert_allclose(
        ops.convert_to_numpy(model.decode(start, model.encode(prompt))),
        ops.convert_to_numpy(full["last_hidden_state"]),
        atol=1e-5,
    )
    without, with_ones = (
        model.generate(prompt, mask, max_new_tokens=4, eos_token_id=-1)
        for mask in (None, ones)
    )
    np.testing.assert_array_equal(
        ops.convert_to_numpy(without), ops.convert_to_numpy(with_ones)
    )


@pytest.mark.parametrize("attention", _V4_ATTENTION)
def test_deepseek_v4_around_the_compression_window(attention):
    """Outputs shorter than, as long as and longer than the 128-token window."""
    model = _build("DeepseekV4TextGenerate", layer_types=(attention,) * 2)
    for batch, prompt_len, total in ((2, 1, 2), (2, 120, 127), (2, 120, 128)):
        _check(model, batch, prompt_len, total)
    for prompt_len in (125, 130):
        _check(model, 2, prompt_len, 135)


def test_deepseek_v4_closes_several_windows_while_generating():
    model = _build(
        "DeepseekV4TextGenerate",
        num_layers=3,
        layer_types=_V4_ATTENTION,
        compress_rate_hca=8,
        index_topk=3,
    )
    _check(model, 2, 5, 30)
