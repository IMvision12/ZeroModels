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
    "ZMSentenceTransformer_embeddinggemma_2",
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


@pytest.mark.parametrize("dtype", ("float32", "bfloat16"))
def test_gemma4_with_towers(dtype):
    with build_dtype_scope(dtype):
        model, inputs = build("Gemma4ConditionalGenerate_vision_audio")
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
    # The last row is the one without text padding.
    assert numpy(ids)[-1].ravel()[0] == numpy(logits)[-1, -1].argmax()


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
