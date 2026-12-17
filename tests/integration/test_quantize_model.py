"""Whole-model weight-only quantization: class, outputs, generation, memory, saving."""

import gc
import weakref

import keras
import numpy as np
import pytest
from keras import layers, ops

from tests.base.model_test_registry import (
    MODEL_TEST_CONFIGS,
    create_test_input,
    instantiate_model,
)
from zeromodels.base.base_mixin import build_dtype_scope
from zeromodels.models.gemma4 import Gemma4ConditionalGenerate
from zeromodels.quantization import dequantize_model, quantize_model
from zeromodels.quantization.quantized_layers import QuantizedDense, QuantizedEmbedding

# Blocks whose sub-layers only get their weights from the model's own dummy forward,
# plus one family (Qwen3) that builds during graph tracing.
MODELS = [
    "Gemma4Model",
    "Gemma4ConditionalGenerate",
    "Gemma4UnifiedConditionalGenerate",
    "Gemma3nTextModel",
    "Gemma3nConditionalGenerate",
    "EmbeddingGemma2SentenceTransformer",
    "GptOssTextGenerate",
    "Qwen3TextGenerate",
]


def numpy(x):
    return ops.convert_to_numpy(ops.cast(x, "float32"))


def build(name):
    keras.utils.set_random_seed(0)
    config = MODEL_TEST_CONFIGS[name]
    model = instantiate_model(config)
    return model, create_test_input(config, model=model)


def outputs(model, inputs):
    return {k: numpy(v) for k, v in model(inputs, training=False).items()}


def cosine(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def float_layers(model):
    kinds = (layers.Dense, layers.EinsumDense, layers.Embedding)
    return [x.path for x in model._flatten_layers() if isinstance(x, kinds)]


@pytest.mark.parametrize("mode, similarity", (("int8", 0.995), ("int4", 0.8)))
@pytest.mark.parametrize("name", MODELS)
def test_quantize_keeps_the_class_and_the_source(name, mode, similarity):
    model, inputs = build(name)
    before = outputs(model, inputs)
    quantized = quantize_model(model, mode)
    assert type(quantized) is type(model) and quantized is not model
    assert quantized._quantization_config.mode == mode
    assert all("lm_head" in path for path in float_layers(quantized))
    after = outputs(quantized, inputs)
    for key in before:
        assert cosine(before[key], after[key]) > similarity, key
    # The source model is untouched.
    for key, value in outputs(model, inputs).items():
        np.testing.assert_array_equal(value, before[key])


@pytest.mark.parametrize("name", [name for name in MODELS if name.endswith("Generate")])
def test_quantized_model_generates_from_its_own_weights(name):
    model, _ = build(name)
    quantized = quantize_model(model, "int8")
    prompt = np.arange(3, 9)[None]
    ids = numpy(quantized.generate(prompt, max_new_tokens=3)).astype("int32")
    # Greedy decoding agrees with the quantized model's own full forward pass.
    logits = outputs(
        quantized, {"input_ids": prompt, "attention_mask": np.ones_like(prompt)}
    )["logits"]
    assert ids.ravel()[0] == logits[0, -1].argmax()


def multimodal_gemma4():
    text = {
        **MODEL_TEST_CONFIGS["Gemma4Model"]["init_kwargs"],
        "hidden_size_per_layer_input": 8,
        "vocab_size_per_layer_input": 128,
    }
    vision = {
        "hidden_size": 48,
        "num_layers": 1,
        "num_heads": 3,
        "num_kv_heads": 3,
        "head_dim": 16,
        "intermediate_size": 64,
        "patch_size": 4,
        "position_embedding_size": 32,
        "pooling_kernel_size": 3,
    }
    audio = {
        "hidden_size": 32,
        "num_layers": 1,
        "num_heads": 4,
        "conv_channels": (128, 4),
        "output_proj_dims": 40,
    }
    keras.utils.set_random_seed(0)
    return Gemma4ConditionalGenerate(
        text_config=text,
        vision_config=vision,
        audio_config=audio,
        image_token_id=120,
        audio_token_id=121,
        video_token_id=122,
    )


def multimodal_inputs():
    rng = np.random.default_rng(0)
    # A 3x6-patch image (2 soft tokens) in room for 36 patches, and 48 audio frames.
    pixels = np.zeros((1, 36, 48), dtype="float32")
    pixels[0, :18] = rng.random((18, 48))
    positions = -np.ones((1, 36, 2), dtype="int32")
    grid = np.meshgrid(np.arange(6), np.arange(3))
    positions[0, :18] = np.stack(grid, axis=-1).reshape(-1, 2)
    ids = np.array([[5, 120, 120, 7, *[121] * 12, 9, 11]], dtype="int32")
    return {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "pixel_values": pixels,
        "pixel_position_ids": positions,
        "input_features": rng.normal(size=(1, 48, 128)).astype("float32"),
        "input_features_mask": np.ones((1, 48), dtype=bool),
    }


@pytest.mark.parametrize("dtype", ("float32", "bfloat16"))
def test_gemma4_with_towers(dtype):
    with build_dtype_scope(dtype):
        model = multimodal_gemma4()
    inputs = multimodal_inputs()
    before = outputs(model, inputs)["logits"]
    quantized = quantize_model(model, "int8")
    logits = quantized(inputs, training=False)["logits"]
    assert cosine(before, numpy(logits)) > 0.99
    # Activations stay in the model's dtype.
    assert keras.backend.standardize_dtype(logits.dtype) == dtype
    assert isinstance(quantized.language_model.token_embedding, QuantizedEmbedding)
    assert isinstance(quantized.embed_vision.embedding_projection, QuantizedDense)
    assert isinstance(quantized.embed_audio.embedding_projection, QuantizedDense)
    media = {k: v for k, v in inputs.items() if k not in ("input_ids",)}
    media.pop("attention_mask")
    ids = quantized.generate(inputs["input_ids"], max_new_tokens=2, **media)
    assert numpy(ids).ravel()[0] == numpy(logits)[0, -1].argmax()


def test_in_place_frees_the_float_weights():
    model, inputs = build("Gemma4ConditionalGenerate")
    lm = model.language_model
    expected = outputs(quantize_model(model, "int8"), inputs)
    dead = [
        weakref.ref(variable._value)
        for variable in (
            lm.token_embedding.embeddings,
            lm.decoder_layers[0].attention.query.kernel,
        )
    ]
    prompt = np.arange(3, 9)[None]
    model.generate(prompt, max_new_tokens=2)  # caches steps that use the weights
    quantized = quantize_model(model, "int8", in_place=True)
    assert quantized is model
    model.generate(prompt, max_new_tokens=2)
    gc.collect()
    assert [ref() for ref in dead] == [None, None]
    for key, value in outputs(model, inputs).items():
        np.testing.assert_allclose(value, expected[key], atol=1e-5)


@pytest.mark.parametrize("name", ("Gemma4ConditionalGenerate", "Gemma3nTextModel"))
def test_quantized_model_saves_and_reloads_quantized(name, tmp_path):
    model, inputs = build(name)
    quantized = quantize_model(model, "int8")
    path = str(tmp_path / "model.keras")
    quantized.save(path)
    reloaded = keras.saving.load_model(path)
    assert type(reloaded) is type(model)
    assert all("lm_head" in path for path in float_layers(reloaded))
    expected = outputs(quantized, inputs)
    for key, value in outputs(reloaded, inputs).items():
        np.testing.assert_allclose(value, expected[key], atol=1e-5)


@pytest.mark.parametrize("name", ("Gemma4ConditionalGenerate", "Gemma3nTextModel"))
def test_dequantize_reverts_to_float_layers(name):
    model, inputs = build(name)
    quantized = quantize_model(model, "int8")
    reverted = dequantize_model(quantized)
    assert type(reverted) is type(model)
    assert reverted._quantization_config is None
    assert not any("Quantized" in type(x).__name__ for x in reverted._flatten_layers())
    assert len(float_layers(reverted)) == len(float_layers(model))
    expected = outputs(quantized, inputs)
    for key, value in outputs(reverted, inputs).items():
        np.testing.assert_allclose(value, expected[key], atol=1e-4)
