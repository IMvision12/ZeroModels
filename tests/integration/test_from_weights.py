"""``from_weights`` takes a repo in one of two forms and refuses everything else.

``"zeromodels/<name>"`` loads Keras weights, ``"hf:<org>/<repo>"`` converts the
original ones. Nothing here needs the network.
"""

import importlib
import inspect

import pytest

import zeromodels.models as models
from zeromodels.auto import AutoZModel, AutoZMTokenizer
from zeromodels.conversion.hf_config import flat_rope_config
from zeromodels.diffusers import ZMDiffusion, ZMDiffusionTokenizer
from zeromodels.sentence_transformers import (
    ZMSentenceTransformer,
    ZMSentenceTransformerTokenizer,
)

BOTH_FORMS = "'zeromodels/<name>'.*'hf:<org>/<repo>'"


def _loadable(family):
    package = importlib.import_module(f"zeromodels.models.{family}")
    return [
        obj
        for name in getattr(package, "__all__", [])
        if inspect.isclass(obj := getattr(package, name, None))
        and hasattr(obj, "from_weights")
    ]


@pytest.mark.parametrize(
    "family", sorted(name for name in dir(models) if not name.startswith("_"))
)
def test_every_class_refuses_a_short_name(family):
    for cls in _loadable(family):
        for name in ("llama3-8b", "hf:llama3-8b"):
            with pytest.raises(ValueError, match=BOTH_FORMS):
                cls.from_weights(name)


@pytest.mark.parametrize(
    "cls",
    [
        AutoZModel,
        AutoZMTokenizer,
        ZMDiffusion,
        ZMDiffusionTokenizer,
        ZMSentenceTransformer,
        ZMSentenceTransformerTokenizer,
    ],
)
def test_shared_classes_refuse_a_short_name(cls):
    with pytest.raises(ValueError, match=BOTH_FORMS):
        cls.from_weights("llama3-8b")


@pytest.mark.parametrize("name", ["LlamaTextGenerate", "LlamaTokenizer"])
@pytest.mark.parametrize(
    "identifier, expected",
    [
        ("zeromodels/some-model", ("from_hub_repo", "zeromodels/some-model")),
        ("someone/my-keras-model", ("from_hub_repo", "someone/my-keras-model")),
        ("hf:meta-llama/Llama-3.2-1B", ("from_hf", "meta-llama/Llama-3.2-1B")),
        ("hf:zeromodels/some-model", ("from_hf", "zeromodels/some-model")),
    ],
)
def test_the_prefix_picks_the_way(name, identifier, expected, monkeypatch):
    cls = getattr(importlib.import_module("zeromodels.models.llama"), name)
    calls = []

    class Loaded:
        pass

    def record(way):
        def load(_, repo, **kwargs):
            calls.append((way, repo))
            return Loaded()

        return classmethod(load)

    monkeypatch.setattr(cls, "from_hub_repo", record("from_hub_repo"))
    monkeypatch.setattr(cls, "from_hf", record("from_hf"))
    if hasattr(cls, "hub_repo_weight_dtype"):
        monkeypatch.setattr(cls, "hub_repo_weight_dtype", staticmethod(lambda _: None))
    cls.from_weights(identifier)
    assert calls == [expected]


def test_a_repo_without_keras_weights_points_to_the_prefix(monkeypatch):
    from zeromodels.conversion import zm_config
    from zeromodels.models.llama import LlamaTextGenerate

    monkeypatch.setattr(zm_config, "load_zm_config", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no zm_config.json.*'hf:<org>/<repo>'"):
        LlamaTextGenerate.from_weights("meta-llama/Llama-3.2-1B")


NEW_ROPE = {"rope_theta": 8000000, "rope_type": "default"}


def test_new_rope_settings_are_read():
    from zeromodels.models.glm5_moe import Glm5MoeTextGenerate

    sizes = {
        "vocab_size": 8,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "intermediate_size": 8,
    }
    config = flat_rope_config(sizes | {"rope_parameters": NEW_ROPE})
    assert Glm5MoeTextGenerate.config_from_hf(config)["rope_theta"] == 8000000


@pytest.mark.parametrize(
    "config, theta, scaling",
    [
        ({"rope_theta": 5.0}, 5.0, None),
        ({"rope_parameters": NEW_ROPE}, 8000000, NEW_ROPE),
        ({"rope_parameters": {"full_attention": NEW_ROPE}}, 8000000, NEW_ROPE),
        ({"rope_parameters": None}, None, None),
        # what the config says itself is kept
        ({"rope_theta": 5.0, "rope_parameters": NEW_ROPE}, 5.0, NEW_ROPE),
        (
            {"rope_scaling": {"factor": 2}, "rope_parameters": NEW_ROPE},
            8e6,
            {"factor": 2},
        ),
    ],
)
def test_flat_rope_config(config, theta, scaling):
    before = repr(config)
    for flat in (
        flat_rope_config(config),
        flat_rope_config({"text_config": config})["text_config"],
    ):
        assert flat.get("rope_theta") == theta
        assert flat.get("rope_scaling") == scaling
    assert repr(config) == before
