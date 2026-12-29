"""Generation on torch skips checks of Keras, and nothing else."""

import threading
from types import SimpleNamespace

import keras
import numpy as np
import pytest

if keras.backend.backend() != "torch":
    pytest.skip("only torch runs layers one by one", allow_module_level=True)

import torch  # noqa: E402
from keras import layers, ops  # noqa: E402

from tests.base.model_test_registry import (  # noqa: E402
    MODEL_TEST_CONFIGS,
    create_test_input,
)
from tests.integration.test_cached_generation import (  # noqa: E402
    TEXT_GENERATORS,
    _build,
)
from zeromodels.base import BaseSeq2SeqGeneration, quick_calls  # noqa: E402

quick = quick_calls.quick_calls
NORMAL_CALL = keras.layers.Layer.__call__
HELPERS = ("any_symbolic_tensors", "convert_to_tensor", "standardize_dtype")


@pytest.fixture(autouse=True)
def keras_is_left_as_it_was():
    short_cuts = quick_calls._short_cuts()
    before = [getattr(module, name) for module, name, _, _ in short_cuts.places]
    yield
    assert keras.layers.Layer.__call__ is NORMAL_CALL
    assert quick_calls._local.run is None and short_cuts.users == 0
    after = [getattr(module, name) for module, name, _, _ in short_cuts.places]
    assert all(a is b for a, b in zip(before, after, strict=True))


@pytest.fixture
def policy():
    before = keras.config.dtype_policy()
    yield keras.config.set_dtype_policy
    keras.config.set_dtype_policy(before)


def run_of_this_thread():
    return quick_calls._local.run


def is_direct(layer):
    """Whether the calls of ``layer`` after the first one go straight to ``call``."""
    return run_of_this_thread().layers[id(layer)][1] is not None


def count_calls(layer, monkeypatch):
    """A list that gets an entry for every call made the normal way."""
    calls, check = [], layer._assert_input_compatibility

    def counted(x):
        calls.append(x)
        return check(x)

    monkeypatch.setattr(layer, "_assert_input_compatibility", counted)
    return calls


def check_both_ways(model, write, step_name, monkeypatch):
    """``write()`` gives the same ids and, to the last bit, the same scores for every
    step with and without the short cuts. ``step_name`` is the method with the scores."""

    def run():
        scores, shares = [], []

        def recorded(*args, **kwargs):
            result = step(*args, **kwargs)
            scores.append((result[0] if type(result) is tuple else result).clone())
            if run_of_this_thread() is not None:
                seen = run_of_this_thread().layers.values()
                shares.append(np.mean([direct is not None for _, direct in seen]))
            return result

        np.random.seed(0)
        with monkeypatch.context() as patch:
            patch.setattr(model, step_name, recorded)
            return ops.convert_to_numpy(write()), scores, shares

    step = getattr(model, step_name)
    with monkeypatch.context() as patch:
        patch.setattr(quick_calls, "_is_possible", lambda: False)
        want, want_scores, shares = run()
    assert not shares
    got, got_scores, shares = run()
    assert shares[-1] > 0.5  # or the short cuts would be of no use here
    np.testing.assert_array_equal(got, want)
    assert len(got_scores) == len(want_scores) == len(shares)
    assert all(map(torch.equal, got_scores, want_scores))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("name", TEXT_GENERATORS)
def test_every_text_model_writes_the_same(name, dtype, monkeypatch, policy):
    policy(dtype)
    model = _build(name)
    prompt = np.array([[5, 8, 9, 11], [6, 7, 20, 21]], "int32")
    check_both_ways(
        model,
        lambda: model.generate(prompt, max_new_tokens=6, eos_token_id=-1),
        "call_with_cache",
        monkeypatch,
    )


@pytest.mark.parametrize("name", ["Bart", "Moonshine", "Speech2Text", "Whisper"])
def test_encoder_decoder_models_write_the_same(name, monkeypatch):
    name += "ConditionalGenerate"
    model = _build(name)
    source = create_test_input(MODEL_TEST_CONFIGS[name])
    del source["decoder_input_ids"]
    if name[:4] != "Bart":
        (source,) = source.values()
    start = np.array([[5, 8], [6, 7]], "int32")
    check_both_ways(
        model,
        lambda: BaseSeq2SeqGeneration.generate(
            model, source, start, max_new_tokens=5, eos_token_id=-1
        ),
        "call_with_cache",
        monkeypatch,
    )


def test_whisper_with_timestamps_writes_the_same(monkeypatch):
    model = _build("WhisperConditionalGenerate")
    sound = create_test_input(MODEL_TEST_CONFIGS["WhisperConditionalGenerate"])
    processor = SimpleNamespace(_special_id=lambda token: 99)
    check_both_ways(
        model,
        lambda: model._generate_with_timestamps(
            sound["input_features"], processor, {}, [3, 4], 5, 1, return_ids=True
        ),
        "call_with_cache",
        monkeypatch,
    )


def test_t5_writes_the_same(monkeypatch):
    model = _build("T5ConditionalGenerate")
    prompt = np.array([[5, 8, 9, 11], [6, 7, 20, 21]], "int32")
    check_both_ways(
        model,
        lambda: model.generate(
            prompt, np.ones_like(prompt), max_new_tokens=5, eos_token_id=-1
        ),
        "project",
        monkeypatch,
    )


@pytest.mark.parametrize("use_cache", [False, True])
def test_locate_anything_writes_the_same(use_cache, monkeypatch):
    model = _build("LocateAnythingConditionalGenerate")
    names = "box_start box_end ref_start ref_end none null switch text_mask eos"
    tokens = {f"{name}_token_id": 100 + i for i, name in enumerate(names.split())}
    tokens |= {"coord_start_token_id": 110, "coord_end_token_id": 120}
    check_both_ways(
        model,
        lambda: model.generate(
            np.array([[5, 8, 9, 11]], "int32"),
            tokenizer=SimpleNamespace(**tokens),
            max_new_tokens=6,
            use_cache=use_cache,
        ),
        "project",
        monkeypatch,
    )


def test_a_layer_is_called_the_normal_way_once(monkeypatch):
    layer, x = layers.Dense(4), ops.ones((2, 3))
    layer(x)
    calls = count_calls(layer, monkeypatch)
    with quick():
        outputs = [layer(x) for _ in range(5)]
        assert is_direct(layer) and len(calls) == 1
    assert all(torch.equal(output, outputs[0]) for output in outputs)
    layer(x)
    assert len(calls) == 2  # outside the block nothing is skipped


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_inputs_are_cast_like_keras_does(dtype):
    class Add(layers.Layer):
        def call(self, x, y=None, pair=(None, None), scale=1):
            self.got = [t.dtype for t in (x, y, *pair) if t is not None]
            return x * scale if y is None else x + y

    layer = Add(dtype=dtype)
    for given in ("float32", "bfloat16", "float64"):
        whole = ops.ones((2, 2), "int32" if given == "float32" else "int64")
        x = ops.ones((2, 2), given)
        for args, kwargs in (
            ((x,), {}),
            ((x, x), {}),
            ((x,), {"y": x, "scale": 2}),
            ((x,), {"pair": (x, None)}),
            ((whole,), {"y": x}),
            ((np.ones((2, 2), given if given != "bfloat16" else "float16"),), {}),
        ):
            want = layer(*args, **kwargs)
            kept = layer.got
            with quick():
                for _ in range(3):
                    got = layer(*args, **kwargs)
                    assert layer.got == kept and got.dtype == want.dtype
                    assert torch.equal(got, want)
                assert is_direct(layer)


def test_a_layer_that_does_not_cast():
    class Same(layers.Layer):
        def call(self, x):
            return x

    x = ops.ones(3, "float64")
    layer = Same(dtype="float32", autocast=False)
    with quick():
        assert [layer(x).dtype for _ in range(3)] == [torch.float64] * 3


def test_mixed_precision_keeps_its_scope(monkeypatch):
    """The kernel is float32 and used as bfloat16, which only the normal way does."""
    inner = layers.Dense(4, dtype="float32")

    class Outer(layers.Layer):
        def build(self, shape):
            self.kernel = self.add_weight(shape=(3, 3))

        def call(self, x):
            assert self.kernel.dtype == "bfloat16"
            return inner(ops.matmul(x, self.kernel))

    layer, x = Outer(dtype="mixed_bfloat16"), ops.ones((2, 3))
    want = layer(x)
    with quick():
        calls = count_calls(inner, monkeypatch)
        for _ in range(3):
            assert torch.equal(layer(x), want)
        assert not is_direct(layer) and is_direct(inner)
        assert len(calls) == 3  # inside the scope of the other layer
        inner(x)
        assert len(calls) == 3


def test_masks_reach_every_layer():
    class Seen(layers.Layer):
        supports_masking = True

        def call(self, x, mask=None):
            masks.append(mask)
            return x

    masks, seen = [], Seen()
    embed = layers.Embedding(5, 4, mask_zero=True)
    middle = layers.Activation("relu")  # passes the mask on
    ids = ops.convert_to_tensor([[1, 2, 0]])
    with quick():
        for _ in range(3):
            seen(middle(embed(ids)))
        plain = ops.ones((1, 3, 4))
        seen(plain)
        assert not is_direct(embed) and is_direct(seen)
        out = seen(plain, mask=ops.convert_to_tensor([[True, False, True]]))
        assert out._keras_mask.tolist() == [[True, False, True]]
    assert [m if m is None else m.tolist() for m in masks[:4]] == [
        [[True, True, False]]
    ] * 3 + [None]


def test_training_reaches_the_layers_inside():
    class Inner(layers.Layer):
        def call(self, x, training=None):
            seen.append(training)
            return x

    class Outer(layers.Layer):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def call(self, x, training=False):
            return self.inner(x)

    seen, layer, x = [], Outer(), ops.ones(3)
    with quick():
        layer(x)
        layer(x)
        assert not any(seen)
        layer(x, training=True)
        assert seen[-1] is True
        layer(x)
        assert not seen[-1]


@pytest.mark.parametrize("default", [None, False])
def test_an_inner_layer_that_trains_unless_told_otherwise(default):
    class Inner(layers.Layer):
        def call(self, x, training=True):
            seen.append(training)
            return x

    class Outer(layers.Layer):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def call(self, x, training=default):
            return self.inner(x)

    seen, layer, x = [], Outer(), ops.ones(3)
    layer(x)
    seen.clear()  # building it called it too
    layer(x)
    with quick():
        for _ in range(3):
            layer(x)
    assert len(seen) == 4 and len(set(seen)) == 1


@pytest.mark.skipif(
    not hasattr(layers.Layer, "_calibration_capture"), reason="new in Keras 3.16"
)
def test_a_layer_that_is_being_calibrated():
    layer, x, seen = layers.Dense(3), ops.ones((2, 3)), []
    layer(x)
    object.__setattr__(layer, "_calibration_capture", seen.append)
    with quick():
        for _ in range(3):
            layer(x)
    assert len(seen) == 3


def test_layers_that_need_the_normal_way():
    class On(layers.Layer):
        def call(self, x, training=True):
            return x

    class Named(layers.Layer):
        def __init__(self):
            super().__init__()
            self._register_call_context_args("mode")

        def call(self, x, mode=None):
            return x

    hooked = layers.Dense(3)
    hooked.build((None, 3))
    hook_calls = []
    hooked.register_forward_hook(lambda *_: hook_calls.append(1))
    with keras.RematScope(mode="full"):
        remat = layers.Dense(3)
    regular = layers.Dense(3, activity_regularizer="l2")
    with quick():
        x = ops.ones((2, 3))
        for layer in (On(), Named(), hooked, remat, regular):
            for _ in range(3):
                layer(x)
            assert not is_direct(layer), layer
    assert len(hook_calls) == 3 and len(regular.losses) == 1


def test_a_hook_on_all_modules():
    calls, layer, x = [], layers.Dense(3), ops.ones((2, 3))
    hook = torch.nn.modules.module.register_module_forward_hook(
        lambda *_: calls.append(1)
    )
    try:
        with quick():
            assert run_of_this_thread() is None
            layer(x)
            layer(x)
    finally:
        hook.remove()
    assert len(calls) == 2


def test_a_quantized_layer():
    layer, x = layers.Dense(8), ops.convert_to_tensor(np.eye(6, dtype="float32"))
    layer(x)
    layer.quantize("int8")
    want = layer(x)
    with quick():
        assert all(torch.equal(layer(x), want) for _ in range(3))
        assert is_direct(layer)


def test_inputs_that_keras_refuses():
    layer, x = layers.Dense(3), ops.ones((2, 3))
    with quick():
        layer(x)
        layer(x)
        for wrong in ((x, 3), ("text",)):
            with pytest.raises((ValueError, TypeError)):
                layer(*wrong)


def test_a_model_can_be_built_meanwhile():
    def build():
        inputs = keras.Input((3,))
        x = layers.Dense(4, activation="relu")(inputs)
        return keras.Model(inputs, layers.Concatenate()([x, ops.sin(x)]))

    results, x = [], ops.ones((2, 3))

    def other_thread():
        try:
            assert run_of_this_thread() is None
            results.append(build()(x).shape)
        except Exception as error:
            results.append(error)

    with quick():
        assert build()(x).shape == (2, 8)
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()
    assert results == [(2, 8)]


def test_two_threads_generate(monkeypatch):
    model = _build("Qwen3TextGenerate")
    prompts = [np.array([[5 + i, 8, 9]], "int32") for i in range(4)]
    write = lambda p: model.generate(p, max_new_tokens=8, eos_token_id=-1)  # noqa: E731
    want, got = [write(p) for p in prompts], [None] * 4

    def work(i):
        for _ in range(3):
            got[i] = write(prompts[i])

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    np.testing.assert_array_equal(np.stack(got), np.stack(want))


@pytest.mark.parametrize("first_out", ["other", "quick"])
def test_another_replacement_of_the_call(first_out):
    """Loading a model replaces it too, and may start or end in another thread."""
    layer_class, layer, x = keras.layers.Layer, layers.Dense(3), ops.ones((2, 3))
    for other_first in (True, False):
        block = quick()
        if not other_first:
            block.__enter__()
        before = layer_class.__call__
        layer_class.__call__ = lambda self, *a, **k: before(self, *a, **k)
        if other_first:
            block.__enter__()
        layer(x)
        if first_out == "quick":
            block.__exit__(None, None, None)
            layer_class.__call__ = before
        else:
            layer_class.__call__ = before
            block.__exit__(None, None, None)
        layer(x)
        with quick():  # whatever was left behind does no harm
            layer(x)
            layer(x)
            assert is_direct(layer)
        assert layer_class.__call__ is NORMAL_CALL


def test_an_error_ends_the_block():
    with pytest.raises(RuntimeError, match="stop"), quick():
        with quick():  # one inside the other
            pass
        assert run_of_this_thread() is not None
        raise RuntimeError("stop")


def test_the_helpers_answer_like_the_originals():
    short_cuts = quick_calls._short_cuts()
    originals = {normal.__name__: normal for _, _, normal, _ in short_cuts.places}
    quicks = {normal.__name__: new for _, _, normal, new in short_cuts.places}
    assert set(originals) == set(HELPERS)
    x, symbol = ops.ones((2, 3)), keras.KerasTensor((2, 3))
    variable = keras.Variable(np.ones(3, "float32"))

    def result(function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            return type(error)

    name = "any_symbolic_tensors"
    for args in (None, (), (x,), (x, 1, None, "a"), (variable, x.shape), ((2, 3),)):
        for kwargs in (None, {}, {"a": x}, {"a": (x, [x])}, {"a": {"b": x}}):
            assert quicks[name](args, kwargs) is originals[name](args, kwargs) is False
    for args in ((symbol,), (x, (x, symbol)), ([x, [symbol]],), ({"a": symbol},)):
        assert quicks[name](args) is quicks[name]((), {"a": args}) is True

    name = "standardize_dtype"
    for dtype in ("float32", torch.bfloat16, float, int, bool, np.dtype("int8"), "no"):
        for _ in range(2):
            assert result(quicks[name], dtype) == result(originals[name], dtype)
    before = keras.config.floatx()
    try:
        for floatx in ("float16", "float32"):
            keras.config.set_floatx(floatx)
            assert quicks[name](None) == floatx
    finally:
        keras.config.set_floatx(before)

    name = "convert_to_tensor"
    with quick():
        values = (x, x.double(), x.int(), variable, 1, 2.5, [1, 2], [x, x], np.eye(2))
        for value in values:
            for dtype in (None, "float32", "int32", "uint16", torch.float32, "no"):
                for _ in range(2):
                    want = result(originals[name], value, dtype)
                    got = result(quicks[name], value, dtype)
                    if isinstance(want, type):
                        assert got is want
                        continue
                    assert got.dtype == want.dtype and torch.equal(got, want)
                    assert (got is value) == (want is value)
        with keras.device("meta"):
            assert quicks[name](x).device.type == "meta"
        assert quicks[name](x.double(), "float64").dtype == torch.float64
        assert quicks[name](x) is x
        assert quicks[name](x, sparse=False) is x
