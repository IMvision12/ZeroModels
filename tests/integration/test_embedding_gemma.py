"""EmbeddingGemma 300M and EmbeddingGemma 2 against their transformers references.

Both sides are tiny and randomly initialized, so nothing is downloaded: the transformers
model provides the config and the weights, and the converters under test load them.
"""

import json

import numpy as np
import pytest
from keras import layers, ops, saving
from PIL import Image

from zeromodels.models.embedding_gemma2 import (
    EmbeddingGemma2Config,
    EmbeddingGemma2Model,
    EmbeddingGemma2Processor,
    EmbeddingGemma2TextModel,
    EmbeddingGemma2Tokenizer,
    EmbeddingGemma2VideoProcessor,
)
from zeromodels.quantization import quantize_model
from zeromodels.sentence_transformers import ZMSentenceTransformer

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

IMAGE, AUDIO, VIDEO = 250, 251, 252
PATCHES = 4 * 9  # room for 4 soft tokens per image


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


# ---- EmbeddingGemma 2 ----------------------------------------------------------------


@pytest.fixture(scope="module")
def pair():
    """A tiny transformers EmbeddingGemma 2 and the Keras model converted from it."""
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
            "num_hidden_layers": 2,
            "num_attention_heads": 3,
            "num_key_value_heads": 3,
            "head_dim": 16,
            "position_embedding_size": 32,
        },
        audio_config={
            "model_type": "gemma4_audio",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "output_proj_dims": 40,
            "subsampling_conv_channels": [128, 4],
            "use_clipped_linears": True,
        },
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        audio_token_id=AUDIO,
    )
    config._attn_implementation = "eager"
    reference = randomize(transformers.EmbeddingGemma2Model(config))
    model = EmbeddingGemma2Model(
        **EmbeddingGemma2Model.config_from_hf(config.to_dict())
    )
    EmbeddingGemma2Model.transfer_from_hf(model, state_dict(reference))
    assert len(model.weights) == len(reference.state_dict())
    return reference, model


def patches(rng, grids):
    """Random patches for each (height, width) grid, padded to ``PATCHES``."""
    pixels = np.zeros((len(grids), PATCHES, 768), dtype="float32")
    positions = -np.ones((len(grids), PATCHES, 2), dtype="int32")
    for i, (h, w) in enumerate(grids):
        pixels[i, : h * w] = rng.random((h * w, 768))
        grid = np.meshgrid(np.arange(w), np.arange(h))
        positions[i, : h * w] = np.stack(grid, axis=-1).reshape(-1, 2)
    return pixels, positions, [h * w // 9 for h, w in grids]


def batch(kind):
    """Sequences plus media inputs; images of one batch fill their patches unevenly."""
    rng = np.random.default_rng(0)
    text = lambda n: list(rng.integers(3, 200, n))  # noqa: E731
    images, image_positions, image_tokens = patches(rng, [(6, 6), (3, 6), (3, 9)])
    frames, frame_positions, frame_tokens = patches(rng, [(3, 6), (3, 6)])
    audio = rng.normal(size=(2, 64, 128)).astype("float32")
    audio_mask = np.ones((2, 64), dtype=bool)
    audio_mask[1, 37:] = False
    image = [[IMAGE] * n for n in image_tokens]
    video = [x for n in frame_tokens for x in [7, *[VIDEO] * n, 8]]
    clip = [[AUDIO] * int(m[::2][::2].sum()) for m in audio_mask]

    image_inputs = {"pixel_values": images, "pixel_position_ids": image_positions}
    video_inputs = {
        "pixel_values_videos": frames,
        "video_position_ids": frame_positions,
    }
    audio_inputs = {"input_features": audio, "input_features_mask": audio_mask}
    return {
        "text": ([text(30), text(9), text(17)], {}),
        "image": (
            [text(4) + image[0] + text(3) + image[1], image[2] + text(2)],
            image_inputs,
        ),
        "video": ([text(4) + video + text(3), text(5)], video_inputs),
        "audio": ([text(2) + clip[0] + text(3), clip[1]], audio_inputs),
        "mixed": (
            [
                text(3) + image[0] + clip[0] + text(2) + image[1],
                text(6),
                video + image[2] + clip[1],
            ],
            {**image_inputs, **video_inputs, **audio_inputs},
        ),
    }[kind]


def assert_matches(reference, model, sequences, media):
    ids, mask = pad(sequences)
    hf_media = {
        k.replace("pixel_position_ids", "image_position_ids"): torch.tensor(v)
        for k, v in media.items()
    }
    for key in ("image_position_ids", "video_position_ids"):
        if key in hf_media:
            hf_media[key] = hf_media[key].long()
    if "pixel_values_videos" in media:
        hf_media["num_frames_per_video"] = torch.tensor([2])
    with torch.no_grad():
        hidden = reference(
            input_ids=torch.tensor(ids).long(),
            attention_mask=torch.tensor(mask).long(),
            **hf_media,
        ).last_hidden_state.numpy()
    actual = model({"input_ids": ids, "attention_mask": mask, **media}, training=False)
    weights = mask[..., None]
    pooled = (hidden * weights).sum(1) / weights.sum(1)
    pooled /= np.linalg.norm(pooled, axis=-1, keepdims=True)
    np.testing.assert_allclose(
        numpy(actual["last_hidden_state"]) * weights, hidden * weights, atol=2e-4
    )
    np.testing.assert_allclose(numpy(actual["embeddings"]), pooled, atol=2e-5)


@pytest.mark.parametrize("kind", ("text", "image", "video", "audio", "mixed"))
def test_embeddinggemma_2_matches_transformers(pair, kind):
    assert_matches(*pair, *batch(kind))


def test_text_model_loads_the_text_part_of_the_full_checkpoint(pair):
    reference, full = pair
    model = EmbeddingGemma2TextModel(**full.text_config)
    EmbeddingGemma2TextModel.transfer_from_hf(model, state_dict(reference))
    assert_matches(reference, model, *batch("text"))


def test_text_model_loads_from_a_hosted_full_repo(pair, monkeypatch, tmp_path):
    from zeromodels.base import base_mixin
    from zeromodels.conversion import zm_config

    reference, full = pair
    full.save_weights(str(tmp_path / "model.weights.h5"))
    zm_config.write_zm_config(
        str(tmp_path), EmbeddingGemma2Model, "embeddinggemma-2", full.config
    )
    spec = json.loads((tmp_path / "zm_config.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(zm_config, "load_zm_config", lambda repo_id: spec)
    monkeypatch.setattr(base_mixin, "resolve_weights_url", lambda url: url)
    monkeypatch.setattr(
        base_mixin, "download_weights", lambda url: str(tmp_path / "model.weights.h5")
    )
    model = EmbeddingGemma2TextModel.from_weights(
        "zeromodels/embeddinggemma-2", load_dtype="float32"
    )
    assert type(model) is EmbeddingGemma2TextModel
    assert_matches(reference, model, *batch("text"))


def test_save_and_load_keeps_media_optional(pair, tmp_path):
    reference, model = pair
    path = str(tmp_path / "model.keras")
    model.save(path)
    loaded = saving.load_model(path)
    assert_matches(reference, loaded, *batch("mixed"))
    assert_matches(reference, loaded, *batch("text"))


def test_media_without_its_tower_is_an_error(pair):
    model = EmbeddingGemma2Model(text_config=pair[1].text_config)
    ids = np.ones((1, 4), dtype="int32")
    media = batch("image")[1]
    with pytest.raises(ValueError, match="vision_config"):
        model({"input_ids": ids, "attention_mask": ids, **media})


def test_config_round_trip_keeps_absent_towers_absent(pair):
    model = EmbeddingGemma2Model(text_config=pair[1].text_config)
    config = EmbeddingGemma2Config.from_dict(model.config.to_dict())
    assert config.vision_config is None and config.audio_config is None
    assert EmbeddingGemma2Model(config).count_params() == model.count_params()


# ---- preprocessing -------------------------------------------------------------------


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """Character-level stand-in with the checkpoint's special tokens and bos/eos rule."""
    from tokenizers import AddedToken, Regex, Tokenizer, models
    from tokenizers.pre_tokenizers import Split
    from tokenizers.processors import TemplateProcessing

    special = "<pad> <eos> <bos> <unk>".split()
    special += (
        "<|image|> <|image> <image|> <|audio|> <|audio> <audio|> <|video|>".split()
    )
    vocab = special + [chr(i) for i in range(32, 127)]
    tok = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>")
    )
    tok.pre_tokenizer = Split(Regex("."), "isolated")
    tok.add_special_tokens([AddedToken(t, normalized=False) for t in special])
    tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 2), ("<eos>", 1)]
    )
    path = tmp_path_factory.mktemp("tokenizer") / "tokenizer.json"
    tok.save(str(path))
    return EmbeddingGemma2Tokenizer(tokenizer_file=str(path))


@pytest.fixture(scope="module")
def processor(tokenizer):
    return EmbeddingGemma2Processor(tokenizer=tokenizer)


def count(inputs, token_id):
    return (numpy(inputs["input_ids"]) == token_id).sum(axis=1).tolist()


def soft_tokens(positions):
    return ((numpy(positions) != -1).all(-1).sum(-1) // 9).tolist()


def test_each_text_gets_its_own_media(processor):
    wide, tall = Image.new("RGB", (640, 480)), Image.new("RGB", (300, 900))
    inputs = processor(text=["a <|image|>", "b", "<|image|> c"], images=[wide, tall])
    first, second = soft_tokens(inputs["pixel_position_ids"])
    assert count(inputs, processor.tokenizer.image_token_id) == [first, 0, second]


def test_media_alone_give_one_sequence_per_entry(processor):
    image = Image.new("RGB", (64, 64))
    clip = np.zeros(16000, dtype="float32")
    assert processor(images=[image, image])["input_ids"].shape[0] == 2
    assert processor(images=[[image, image]])["input_ids"].shape[0] == 1
    assert processor(audio=clip)["input_ids"].shape[0] == 1
    # A list of frames is one video.
    inputs = processor(videos=[[image, image, image]])
    assert inputs["input_ids"].shape[0] == 1
    assert inputs["pixel_values_videos"].shape[0] == 3
    expected = sum(soft_tokens(inputs["video_position_ids"]))
    assert count(inputs, processor.tokenizer.video_token_id) == [expected]


def test_placeholder_mismatch_is_an_error(processor):
    with pytest.raises(ValueError, match="placeholder"):
        processor(text=["no marker"], images=[Image.new("RGB", (64, 64))])


def test_conversation_is_concatenated_without_role_markers(tokenizer):
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "a "}, {"type": "image"}],
        },
        {"role": "system", "content": "sys "},
        {
            "role": "user",
            "content": [{"type": "text", "text": "<|audio|> b"}, {"type": "audio"}],
        },
    ]
    assert tokenizer.apply_chat_template(messages) == "sys a <|image|><|audio|> b"


def test_tokenizer_wraps_in_bos_and_eos_and_pads_right(tokenizer):
    inputs = tokenizer(["ab", "a"])
    ids, mask = numpy(inputs["input_ids"]), numpy(inputs["attention_mask"])
    assert ids[:, 0].tolist() == [tokenizer.bos_token_id] * 2
    assert ids[0, 3] == ids[1, 2] == tokenizer.eos_token_id
    assert ids[1, 3] == tokenizer.pad_token_id and mask[1].tolist() == [1, 1, 1, 0]


def test_video_sampling_is_one_fps_capped_at_32_frames():
    from zeromodels.utils.video_util import VideoMetadata

    processor = EmbeddingGemma2VideoProcessor()

    def sample(frames, fps):
        metadata = VideoMetadata(
            total_num_frames=frames, fps=fps, duration=frames / fps if fps else None
        )
        return processor.sample_indices(metadata).tolist()

    assert sample(250, 25.0) == list(range(0, 250, 25))
    assert sample(5, None) == [0, 1, 2, 3, 4]
    long = sample(25 * 100, 25.0)
    assert len(long) == 32 and long[0] == 0 and long[-1] == 99 * 25


def test_int8_embeddinggemma_2_only_rounds_the_weights(pair):
    _, model = pair
    sequences, media = batch("mixed")
    ids, mask = pad(sequences)
    inputs = {"input_ids": ids, "attention_mask": mask, **media}
    quantized = quantize_model(model, "int8")
    assert type(quantized) is EmbeddingGemma2Model

    rounded = EmbeddingGemma2Model.from_config(model.get_config())
    rounded.set_weights(model.get_weights())
    for layer in rounded._flatten_layers():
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
        numpy(quantized(inputs, training=False)["embeddings"]),
        numpy(rounded(inputs, training=False)["embeddings"]),
        atol=1e-5,
    )
