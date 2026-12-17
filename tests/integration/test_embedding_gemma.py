"""EmbeddingGemma 300M and EmbeddingGemma 2 against their transformers references.

Both sides are tiny and randomly initialized, so nothing is downloaded: the transformers
model provides the config and the weights, and the converters under test load them.
"""

import json

import numpy as np
import pytest
from keras import layers, ops, saving

from zeromodels.sentence_transformers import (
    ZMSentenceTransformer,
    ZMSentenceTransformerTokenizer,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def numpy(x):
    return ops.convert_to_numpy(x)


def randomize(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.05 * torch.randn(param.shape, generator=generator))
        for name, buffer in model.named_buffers():
            if name.endswith("layer_scalar"):
                buffer.fill_(0.7)
            elif name.endswith(("input_min", "output_min")):
                buffer.fill_(-3.0)
            elif name.endswith(("input_max", "output_max")):
                buffer.fill_(3.0)
    return model.float().eval()


def state_dict(model):
    return {k: v.detach().numpy() for k, v in model.state_dict().items()}


def pad(sequences):
    length = max(map(len, sequences))
    ids = np.zeros((len(sequences), length), dtype="int32")
    mask = np.zeros_like(ids)
    for i, sequence in enumerate(sequences):
        ids[i, : len(sequence)] = sequence
        mask[i, : len(sequence)] = 1
    return ids, mask


# ---- EmbeddingGemma 300M -------------------------------------------------------------


def test_embeddinggemma_300m_matches_transformers():
    config = transformers.Gemma3TextConfig(
        vocab_size=100,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=7,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=16,
        query_pre_attn_scalar=16,
        sliding_window=8,
        use_bidirectional_attention=True,
    )
    reference = randomize(transformers.Gemma3TextModel(config))
    dense = [
        torch.nn.Linear(48, 96, bias=False),
        torch.nn.Linear(96, 40, bias=False),
    ]
    model = ZMSentenceTransformer(
        **ZMSentenceTransformer.config_from_hf(config.to_dict()),
        projection_hidden_dim=96,
        projection_dim=40,
        projection_use_bias=False,
    )
    model._st_dense_states = [
        {"linear.weight": d.weight.detach().numpy()} for d in dense
    ]
    ZMSentenceTransformer.transfer_from_hf(model, state_dict(reference))

    rng = np.random.default_rng(0)
    ids, mask = pad([list(rng.integers(3, 100, n)) for n in (30, 17, 5)])
    with torch.no_grad():
        hidden = reference(
            input_ids=torch.tensor(ids).long(), attention_mask=torch.tensor(mask).long()
        ).last_hidden_state
        weights = torch.tensor(mask)[..., None].float()
        pooled = (hidden * weights).sum(1) / weights.sum(1)
        expected = torch.nn.functional.normalize(dense[1](dense[0](pooled)), dim=-1)
    actual = model({"input_ids": ids, "attention_mask": mask}, training=False)
    np.testing.assert_allclose(
        numpy(actual["token_embeddings"]) * mask[..., None],
        hidden.numpy() * mask[..., None],
        atol=5e-5,
    )
    np.testing.assert_allclose(numpy(actual["embeddings"]), expected.numpy(), atol=5e-6)


def test_causal_gemma3_is_not_accepted_as_a_sentence_encoder():
    config = transformers.Gemma3TextConfig(num_hidden_layers=2).to_dict()
    with pytest.raises(ValueError, match="bidirectional"):
        ZMSentenceTransformer.config_from_hf(config)


# ---- EmbeddingGemma 2 (text) ---------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    """A tiny transformers EmbeddingGemma 2, vision and audio towers included."""
    if not hasattr(transformers, "EmbeddingGemma2Model"):
        pytest.skip("this transformers version has no EmbeddingGemma 2")
    config = transformers.EmbeddingGemma2Config(
        text_config={
            "vocab_size": 256,
            "hidden_size": 48,
            "intermediate_size": 96,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "hidden_size_per_layer_input": 24,
            "embedding_dim": 40,
            "sliding_window": 5,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 48,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 3,
            "num_key_value_heads": 3,
            "head_dim": 16,
            "position_embedding_size": 32,
        },
        audio_config={
            "model_type": "gemma4_audio",
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "output_proj_dims": 40,
            "subsampling_conv_channels": [128, 4],
        },
        image_token_id=250,
        video_token_id=251,
        audio_token_id=252,
    )
    config._attn_implementation = "eager"
    return randomize(transformers.EmbeddingGemma2Model(config))


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """Character-level stand-in with the checkpoint's special tokens and bos/eos rule."""
    from tokenizers import Regex, Tokenizer, models
    from tokenizers.pre_tokenizers import Split
    from tokenizers.processors import TemplateProcessing

    special = ["<pad>", "<eos>", "<bos>", "<unk>"]
    vocab = special + [chr(i) for i in range(32, 127)]
    tok = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>")
    )
    tok.pre_tokenizer = Split(Regex("."), "isolated")
    tok.add_special_tokens(special)
    tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 2), ("<eos>", 1)]
    )
    return tok


REPO = "hf:google/embeddinggemma-2"
TEXTS = [
    "task: search result | query: which planet is red?",
    "title: none | text: Mars",
    "title: none | text: " + "a long document " * 40,  # over 384 tokens
]


@pytest.fixture
def revision(reference, tokenizer, monkeypatch, tmp_path):
    """A local stand-in for google/embeddinggemma-2, metadata files as published."""
    reference.save_pretrained(tmp_path)
    kinds = {
        "": "base.modules.transformer.Transformer",
        "1_Pooling": "sentence_transformer.modules.pooling.Pooling",
        "2_Normalize": "base.modules.normalize.Normalize",
    }
    files = {
        "modules.json": [
            {"idx": i, "path": path, "type": f"sentence_transformers.{kind}"}
            for i, (path, kind) in enumerate(kinds.items())
        ],
        "1_Pooling/config.json": {
            "embedding_dimension": 40,
            "pooling_mode": "mean",
            "include_prompt": True,
        },
        "sentence_bert_config.json": {"transformer_task": "feature-extraction"},
        "config_sentence_transformers.json": {"similarity_fn_name": "cosine"},
        "tokenizer_config.json": {
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "padding_side": "right",
            "model_max_length": 1000000000000000019884624838656,
        },
    }
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    tokenizer.save(str(tmp_path / "tokenizer.json"))

    def download(repo_id, filename, **kwargs):
        from huggingface_hub.utils import EntryNotFoundError

        if not (tmp_path / filename).exists():
            raise EntryNotFoundError(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(
        "zeromodels.conversion.hf_download_utils.hf_hub_download", download
    )
    return "0" * 40


@pytest.fixture
def expected(reference, tokenizer):
    ids, mask = pad([tokenizer.encode(text).ids for text in TEXTS])
    with torch.no_grad():
        hidden = reference(
            input_ids=torch.tensor(ids).long(), attention_mask=torch.tensor(mask).long()
        ).last_hidden_state.numpy()
    pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    return pooled / np.linalg.norm(pooled, axis=-1, keepdims=True)


def load(revision, **kwargs):
    return (
        ZMSentenceTransformer.from_weights(REPO, revision=revision, **kwargs),
        ZMSentenceTransformerTokenizer.from_weights(REPO, revision=revision),
    )


def test_embeddinggemma_2_matches_transformers(expected, revision, tmp_path):
    model, tokenizer = load(revision)
    assert model.backbone_type == "embedding_gemma2"
    assert model.pooling == "mean" and model.normalize_embeddings
    # No limit is declared, so the model's own applies instead of a default.
    assert model.max_seq_len == tokenizer.max_seq_len == 262144

    actual = model.encode(TEXTS, tokenizer, batch_size=2)
    np.testing.assert_allclose(actual, expected, atol=2e-5)
    assert model.encode([], tokenizer).shape == (0, 40)

    path = str(tmp_path / "model.keras")
    model.save(path)
    reloaded = saving.load_model(path)
    np.testing.assert_allclose(reloaded.encode(TEXTS, tokenizer), actual, atol=1e-5)


def test_embeddinggemma_2_loads_from_the_bare_text_encoder(reference, revision):
    model, tokenizer = load(revision)
    bare = ZMSentenceTransformer.from_config(model.get_config())
    ZMSentenceTransformer.transfer_from_hf(bare, state_dict(reference.language_model))
    np.testing.assert_allclose(
        bare.encode(TEXTS, tokenizer), model.encode(TEXTS, tokenizer), atol=1e-6
    )


def test_embeddinggemma_2_reads_only_the_text_weights(revision, monkeypatch):
    from zeromodels.conversion.hf_download_utils import LazyStateDict

    read, get = [], LazyStateDict.__getitem__
    monkeypatch.setattr(
        LazyStateDict,
        "__getitem__",
        lambda self, key: read.append(key) or get(self, key),
    )
    model, _ = load(revision)
    assert len(read) == len(model.weights)
    assert all("language_model." in key for key in read)


def test_int8_embeddinggemma_2_only_rounds_the_weights(revision):
    model, tokenizer = load(revision)
    quantized, _ = load(revision, quantization="int8")
    assert type(quantized) is ZMSentenceTransformer
    for layer in model._flatten_layers():
        if isinstance(layer, (layers.Dense, layers.Embedding)):
            weight, axis = (
                (layer.kernel, 0)
                if isinstance(layer, layers.Dense)
                else (layer.embeddings, 1)
            )
            value = numpy(weight)
            scale = np.abs(value).max(axis=axis, keepdims=True) / 127
            weight.assign(np.round(value / scale) * scale)
    np.testing.assert_allclose(
        quantized.encode(TEXTS, tokenizer), model.encode(TEXTS, tokenizer), atol=1e-5
    )


def test_explicit_sequence_limit_truncates(revision):
    tokenizer = ZMSentenceTransformerTokenizer.from_weights(
        REPO, revision=revision, max_seq_len=16
    )
    ids = numpy(tokenizer(TEXTS)["input_ids"])
    assert ids.shape == (3, 16)
    assert (ids[:, -1] == tokenizer.eos_token_id).all()


def test_auto_classes_load_embeddinggemma_2(expected, revision):
    from zeromodels import AutoZModel, AutoZMTokenizer

    model = AutoZModel.from_weights(REPO, revision=revision)
    tokenizer = AutoZMTokenizer.from_weights(REPO, revision=revision)
    assert type(model) is ZMSentenceTransformer
    np.testing.assert_allclose(model.encode(TEXTS, tokenizer), expected, atol=2e-5)
