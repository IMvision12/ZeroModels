import numpy as np
from keras import ops


def qwen_vl_input(
    batch_size=2, grid=(1, 4, 4), patch_dim=1176, image_token_id=4, merge=2
):
    """Multimodal input for the Qwen-VL models: pre-patchified image patches +
    input_ids with the right number of image-placeholder tokens per row."""
    t, gh, gw = grid
    n_patches = t * gh * gw
    n_merged = t * (gh // merge) * (gw // merge)
    seq = n_merged + 2
    ids = np.zeros((batch_size, seq), dtype="int32")
    ids[:, 0] = 10
    ids[:, 1 : 1 + n_merged] = image_token_id
    ids[:, -1] = 11
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "pixel_values": ops.ones((batch_size * n_patches, patch_dim)),
        "image_grid_thw": ops.convert_to_tensor(
            np.tile(np.array(grid, dtype="int32"), (batch_size, 1))
        ),
    }


def qwen_text_input(batch_size=2, seq_len=6, vocab_size=128):
    """Token-id input for the pure-text Qwen LLMs (Qwen2 / Qwen3 / Qwen3.5)."""
    ids = np.tile(np.arange(seq_len, dtype="int32") % vocab_size, (batch_size, 1))
    return {"input_ids": ops.convert_to_tensor(ids)}


def causal_lm_input(batch_size=2, seq_len=6, vocab_size=128):
    """Token-id + attention-mask input for functional causal LMs (e.g. GPT-2)."""
    ids = np.tile(np.arange(seq_len, dtype="int32") % vocab_size, (batch_size, 1))
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
    }


def bert_input(batch_size=2, seq_len=16):
    """Token-id / mask / segment input for the BERT encoder models."""
    return {
        "input_ids": ops.ones((batch_size, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
        "token_type_ids": ops.zeros((batch_size, seq_len), dtype="int32"),
    }


def bert_multiple_choice_input(batch_size=2, num_choices=3, seq_len=16):
    """Per-choice token input for BertMultipleChoice: (B, num_choices, seq)."""
    return {
        "input_ids": ops.ones((batch_size, num_choices, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, num_choices, seq_len), dtype="int32"),
        "token_type_ids": ops.zeros((batch_size, num_choices, seq_len), dtype="int32"),
    }


def t5_input(batch_size=2, seq_len=16, decoder_seq_len=8):
    """Encoder + decoder token input for the T5 encoder-decoder models."""
    return {
        "input_ids": ops.ones((batch_size, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
        "decoder_input_ids": ops.ones((batch_size, decoder_seq_len), dtype="int32"),
    }


def t5_encoder_input(batch_size=2, seq_len=16):
    """Token / mask input for the T5 encoder-only + task-head models (they build the
    decoder input from the encoder ids internally)."""
    return {
        "input_ids": ops.ones((batch_size, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
    }


def modernbert_input(batch_size=2, seq_len=16):
    """Token-id / mask input for the ModernBERT encoders (no token-type ids)."""
    return {
        "input_ids": ops.ones((batch_size, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
    }


def modernbert_multiple_choice_input(batch_size=2, num_choices=3, seq_len=16):
    """Per-choice token input for ModernBertMultipleChoice: (B, num_choices, seq)."""
    return {
        "input_ids": ops.ones((batch_size, num_choices, seq_len), dtype="int32"),
        "attention_mask": ops.ones((batch_size, num_choices, seq_len), dtype="int32"),
    }


def roberta_input(batch_size=2, seq_len=16):
    """Token / mask / segment input for the RoBERTa and XLM-R encoders. Token
    ids avoid the pad id (1) so the padding-offset position ids are exercised."""
    ids = np.full((batch_size, seq_len), 5, dtype="int32")
    ids[:, 0] = 0
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.ones((batch_size, seq_len), dtype="int32"),
        "token_type_ids": ops.zeros((batch_size, seq_len), dtype="int32"),
    }


def roberta_multiple_choice_input(batch_size=2, num_choices=3, seq_len=16):
    """Per-choice token input for RoBERTa/XLM-R multiple choice: (B, C, seq)."""
    ids = np.full((batch_size, num_choices, seq_len), 5, dtype="int32")
    ids[..., 0] = 0
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.ones((batch_size, num_choices, seq_len), dtype="int32"),
        "token_type_ids": ops.zeros((batch_size, num_choices, seq_len), dtype="int32"),
    }


def backbone_input(batch_size=2, spatial=32, channels=3):
    return ops.ones((batch_size, spatial, spatial, channels))


def detection_input(batch_size=2, spatial=32, channels=3):
    return ops.ones((batch_size, spatial, spatial, channels))


def segmentation_input(batch_size=2, spatial=32, channels=3):
    return ops.ones((batch_size, spatial, spatial, channels))


def clip_input(batch_size=2, image_size=64, max_seq_len=77):
    return {
        "images": ops.ones((batch_size, image_size, image_size, 3)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def siglip_input(batch_size=2, image_size=64, max_seq_len=64):
    return {
        "images": ops.ones((batch_size, image_size, image_size, 3)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def stable_diffusion_input(
    batch_size=2, sample_size=8, image_size=16, max_seq_len=16, cross_attention_dim=32
):
    # ZMDiffusion's three disconnected paths: UNet (sample / timestep / text
    # context), VAE (image to encode, latent to decode) and the CLIP text tower
    return {
        "sample": ops.ones((batch_size, sample_size, sample_size, 4)),
        "timestep": ops.ones((batch_size,)),
        "encoder_hidden_states": ops.ones(
            (batch_size, max_seq_len, cross_attention_dim)
        ),
        "image": ops.ones((batch_size, image_size, image_size, 3)),
        "latent": ops.ones((batch_size, sample_size, sample_size, 4)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def stable_diffusion_xl_input(
    batch_size=2,
    sample_size=8,
    image_size=16,
    max_seq_len=16,
    cross_attention_dim=64,
    pooled_dim=16,
    num_time_ids=6,
):
    # SDXL adds the UNet's text_time micro-conditioning (pooled text embedding +
    # size / crop ids) and the second text tower's ids to the SD 1.x paths
    return {
        "sample": ops.ones((batch_size, sample_size, sample_size, 4)),
        "timestep": ops.ones((batch_size,)),
        "encoder_hidden_states": ops.ones(
            (batch_size, max_seq_len, cross_attention_dim)
        ),
        "text_embeds": ops.ones((batch_size, pooled_dim)),
        "time_ids": ops.ones((batch_size, num_time_ids)),
        "image": ops.ones((batch_size, image_size, image_size, 3)),
        "latent": ops.ones((batch_size, sample_size, sample_size, 4)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "token_ids_2": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def stable_diffusion_xl_refiner_input(
    batch_size=2,
    sample_size=8,
    image_size=16,
    max_seq_len=16,
    cross_attention_dim=32,
    pooled_dim=16,
    num_time_ids=5,
):
    # the refiner has no first text tower: no token_ids, five time ids
    inputs = stable_diffusion_xl_input(
        batch_size,
        sample_size,
        image_size,
        max_seq_len,
        cross_attention_dim,
        pooled_dim,
        num_time_ids,
    )
    inputs.pop("token_ids")
    return inputs


def stable_diffusion_3_input(
    batch_size=2,
    sample_size=8,
    image_size=16,
    max_seq_len=16,
    text_seq_len=24,
    joint_attention_dim=24,
    pooled_dim=24,
):
    # the MMDiT takes the text tokens (CLIP + T5 length) at the joint width and
    # the pooled CLIP embeddings; the VAE and the two CLIP towers as in SDXL
    return {
        "sample": ops.ones((batch_size, sample_size, sample_size, 4)),
        "timestep": ops.ones((batch_size,)),
        "encoder_hidden_states": ops.ones(
            (batch_size, text_seq_len, joint_attention_dim)
        ),
        "pooled_projections": ops.ones((batch_size, pooled_dim)),
        "image": ops.ones((batch_size, image_size, image_size, 3)),
        "latent": ops.ones((batch_size, sample_size, sample_size, 4)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "token_ids_2": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def qwen_image_input(
    batch_size=2,
    packed_seq=16,
    in_channels=16,
    image_size=32,
    latent_size=8,
    z_dim=4,
    text_seq_len=16,
    joint_attention_dim=32,
    max_seq_len=32,
):
    """Dummy inputs for the Qwen-Image ZMDiffusion graph (packed latents)."""
    return {
        "sample": ops.ones((batch_size, packed_seq, in_channels)),
        "timestep": ops.ones((batch_size,)),
        "encoder_hidden_states": ops.ones(
            (batch_size, text_seq_len, joint_attention_dim)
        ),
        "encoder_hidden_states_mask": ops.ones(
            (batch_size, text_seq_len), dtype="int32"
        ),
        "image": ops.ones((batch_size, image_size, image_size, 3)),
        "latent": ops.ones((batch_size, latent_size, latent_size, z_dim)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def qwen_image_21_input(
    batch_size=2,
    img_seq=16,
    in_channels=16,
    image_size=64,
    latent_size=16,
    z_dim=8,
    text_seq_len=8,
    context_in_dim=32,
    max_seq_len=16,
):
    """Dummy inputs for the Qwen-Image-2.1 ZMDiffusion graph (unpatched latents)."""
    return {
        "sample": ops.ones((batch_size, img_seq, in_channels)),
        "timestep": ops.ones((batch_size,)),
        "encoder_hidden_states": ops.ones((batch_size, text_seq_len, context_in_dim)),
        "encoder_hidden_states_mask": ops.ones(
            (batch_size, text_seq_len), dtype="int32"
        ),
        "image": ops.ones((batch_size, image_size, image_size, 4)),
        "latent": ops.ones((batch_size, latent_size, latent_size, z_dim)),
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def tips_v2_text_input(batch_size=2, max_seq_len=16):
    return {
        "token_ids": ops.ones((batch_size, max_seq_len), dtype="int32"),
        "padding_mask": ops.ones((batch_size, max_seq_len), dtype="int32"),
    }


def sam_input(batch_size=2, image_size=64, num_prompts=1, num_points=1):
    return {
        "pixel_values": ops.ones((batch_size, image_size, image_size, 3)),
        "input_points": ops.ones(
            (batch_size, num_prompts, num_points, 2), dtype="float32"
        ),
        "input_labels": ops.ones((batch_size, num_prompts, num_points), dtype="int32"),
    }


def owlvit_input(batch_size=2, image_size=64, max_seq_len=16, num_queries=2):
    return {
        "pixel_values": ops.ones((batch_size, image_size, image_size, 3)),
        "input_ids": ops.ones((batch_size * num_queries, max_seq_len), dtype="int32"),
    }


def whisper_input(batch_size=2, num_mel_bins=80, mel_length=40, decoder_seq_len=5):
    return {
        "input_features": ops.ones((batch_size, num_mel_bins, mel_length)),
        "decoder_input_ids": ops.zeros((batch_size, decoder_seq_len), dtype="int32"),
    }


def whisper_audio_input(batch_size=2, num_mel_bins=80, mel_length=40):
    return ops.ones((batch_size, num_mel_bins, mel_length))


def speech2text_input(batch_size=2, num_mel_bins=80, feat_length=40, decoder_seq_len=5):
    # Speech2Text fbank features are (batch, time, num_mel_bins) - the transpose
    # of Whisper's (batch, num_mel_bins, time) layout.
    return {
        "input_features": ops.ones((batch_size, feat_length, num_mel_bins)),
        "decoder_input_ids": ops.zeros((batch_size, decoder_seq_len), dtype="int32"),
    }


def moonshine_input(batch_size=2, audio_length=2000, decoder_seq_len=5):
    # Moonshine consumes the raw 16 kHz waveform directly (conv stem, no mel).
    return {
        "input_values": ops.ones((batch_size, audio_length)),
        "decoder_input_ids": ops.zeros((batch_size, decoder_seq_len), dtype="int32"),
    }


def granite_speech_input(
    batch_size=2, frames=15, input_dim=160, window=15, downsample=5, audio_token_id=4
):
    """Audio + text input for Granite Speech: one audio clip per text row, with the
    matching number of <|audio|> placeholder tokens."""
    import math

    n_audio = math.ceil(frames / window) * (window // downsample)
    seq = n_audio + 2
    ids = np.zeros((batch_size, seq), dtype="int32")
    ids[:, 0] = 10
    ids[:, 1 : 1 + n_audio] = audio_token_id
    ids[:, -1] = 11
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.convert_to_tensor(
            np.ones((batch_size, seq), dtype="int32")
        ),
        "input_features": ops.convert_to_tensor(
            np.full((batch_size, frames, input_dim), 0.01, dtype="float32")
        ),
        "input_features_mask": ops.convert_to_tensor(
            np.ones((batch_size, n_audio), dtype=bool)
        ),
    }


def gemma4_multimodal_input(
    batch_size=2,
    patch_size=4,
    frames=48,
    mel_bins=128,
    image_token_id=120,
    audio_token_id=121,
):
    """One image and one clip per row for Gemma 4, alternating between padded inputs and
    ones that fill their room. The padded ones come first, so a padding soft token that is
    not skipped shifts the next row's."""
    rng = np.random.RandomState(0)
    rows, side, pooling = [], 6, 3
    pixels = np.zeros((batch_size, side * side, 3 * patch_size**2), dtype="float32")
    positions = np.full((batch_size, side * side, 2), -1, dtype="int32")
    audio_mask = np.zeros((batch_size, frames), dtype=bool)
    for i in range(batch_size):
        height, clip = (side // 2, frames // 2) if i % 2 == 0 else (side, frames)
        n = height * side
        pixels[i, :n] = rng.rand(n, pixels.shape[-1])
        grid = np.meshgrid(np.arange(side), np.arange(height))
        positions[i, :n] = np.stack(grid, axis=-1).reshape(-1, 2)
        audio_mask[i, :clip] = True
        images, clips = [image_token_id] * (n // pooling**2), [audio_token_id]
        rows.append([5, 8, *images, 7, *clips * (clip // 4), 9, 11])
    ids = np.zeros((batch_size, max(map(len, rows))), dtype="int32")
    mask = np.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, : len(row)], mask[i, : len(row)] = row, 1
    features = rng.standard_normal((batch_size, frames, mel_bins)).astype("float32")
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.convert_to_tensor(mask),
        "pixel_values": ops.convert_to_tensor(pixels),
        "pixel_position_ids": ops.convert_to_tensor(positions),
        "input_features": ops.convert_to_tensor(features),
        "input_features_mask": ops.convert_to_tensor(audio_mask),
    }


def gemma3n_audio_input(
    batch_size=2, frames=64, mel_bins=128, soft_tokens=6, audio_token_id=113
):
    """One clip per row for Gemma 3n, alternating between half-length, padded clips and
    full ones. Every clip takes ``soft_tokens`` slots, between its begin (112) and end
    (114) tokens."""
    rng = np.random.RandomState(0)
    row = [5, 8, 112, *[audio_token_id] * soft_tokens, 114, 9, 11]
    ids = np.tile(np.array(row, dtype="int32"), (batch_size, 1))
    mask = np.ones((batch_size, frames), dtype=bool)
    mask[::2, frames // 2 :] = False
    features = rng.standard_normal((batch_size, frames, mel_bins)).astype("float32")
    return {
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.ones(ids.shape, dtype="int32"),
        "input_features": ops.convert_to_tensor(features),
        "input_features_mask": ops.convert_to_tensor(mask),
    }


def granite_speech5_input(batch_size=2, frames=16, feat_dim=32):
    """Stacked log-mel features + padding mask for the Granite Speech 5.0 CTC
    conformer encoder (``feat_dim == num_mel_bins * 4``)."""
    return {
        "input_features": ops.convert_to_tensor(
            np.full((batch_size, frames, feat_dim), 0.05, dtype="float32")
        ),
        "attention_mask": ops.convert_to_tensor(
            np.ones((batch_size, frames), dtype="int32")
        ),
    }


def grounding_dino_input(batch_size=2, image_size=224):
    """Image + grounding-text input for Grounding DINO: pixel values plus a short
    tokenized prompt whose special tokens ([CLS] . [SEP]) drive the block mask."""
    ids = np.tile(
        np.array([[101, 500, 1012, 800, 102, 102]], dtype="int32"), (batch_size, 1)
    )
    return {
        "pixel_values": ops.convert_to_tensor(
            np.random.RandomState(0)
            .rand(batch_size, image_size, image_size, 3)
            .astype("float32")
        ),
        "input_ids": ops.convert_to_tensor(ids),
        "attention_mask": ops.ones((batch_size, ids.shape[1]), dtype="int32"),
    }


def oneformer_input(batch_size=2, image_size=224, task_seq_len=7):
    return {
        "pixel_values": ops.ones((batch_size, image_size, image_size, 3)),
        "task_inputs": ops.ones((batch_size, task_seq_len)),
    }


def multimodal_vlm_input(model, batch_size=2, seq_len=6, vocab_size=128):
    """Full, self-consistent batch for the functional generative VLMs.

    After the subclassed -> functional migration, every VLM input (text ids,
    attention mask, position ids, image/video pixels and their grids) is a
    required ``keras.Input``, and the pixel patch count has to match the grid.
    Rather than hand-writing one factory per family, build the batch straight
    from the built ``model.inputs`` so it adapts to each signature (Qwen-VL grids,
    MoonViT patches, raw-image towers) and to the active data format. keras orders
    dict inputs alphabetically, so ``pixel_values`` / ``image_grid_thw`` are always
    populated before the ``*_videos`` / ``video_grid_thw`` entries that mirror them.
    """
    specs = [(i.name.split(":")[0], tuple(i.shape), str(i.dtype)) for i in model.inputs]
    has_grid = any(("grid" in n or "hws" in n) for n, _, _ in specs)
    grid = (1, 4, 4)
    t, gh, gw = grid
    merge = 2
    n_patches = t * gh * gw
    n_merged = t * (gh // merge) * (gw // merge)
    # Towers with fully dynamic (variable-resolution) image inputs need a concrete
    # spatial size >= a few patches; the model's image_size is the natural choice.
    image_size_attr = getattr(model, "image_size", None)
    spatial_default = image_size_attr if isinstance(image_size_attr, int) else 64
    # "Prepatched" towers take pixel_values as a flat patch sequence ((N, patch_dim)
    # or, for MoonViT, (N, C, p, p) alongside a grid); the image-placeholder token
    # count in input_ids must equal the merged-patch count.
    prepatched = any(
        n == "pixel_values"
        and ((len(sh) == 2 and sh[1] and sh[1] > 200) or (has_grid and len(sh) == 4))
        for n, sh, _ in specs
    )
    if prepatched:
        seq_len = n_merged + 2
        ids = np.zeros((batch_size, seq_len), dtype="int32")
        ids[:, 0] = 10
        ids[:, 1 : 1 + n_merged] = 4  # image-placeholder token id
        ids[:, -1] = 11
    else:
        ids = np.tile(np.arange(seq_len, dtype="int32") % vocab_size, (batch_size, 1))

    feed = {}
    for n, sh, dt in specs:
        if n == "input_ids":
            feed[n] = ops.convert_to_tensor(ids)
        elif "mask" in n:
            feed[n] = ops.ones((batch_size, ids.shape[1]), dtype="int32")
        elif n == "position_ids":
            shape = [batch_size if d is None else d for d in sh]
            shape[-1] = ids.shape[1]
            feed[n] = ops.convert_to_tensor(np.zeros(shape, dtype="int32"))
        elif "video" in n and "pixel" in n:
            feed[n] = feed[
                "pixel_values"
            ]  # mirror the image; an empty video breaks the ViT
        elif n == "video_grid_thw":
            feed[n] = feed["image_grid_thw"]
        elif "grid_thw" in n:
            feed[n] = ops.convert_to_tensor(
                np.tile(np.array(grid, "int32"), (batch_size, 1))
            )
        elif "hws" in n:
            feed[n] = ops.convert_to_tensor(
                np.tile(np.array([gh, gw], "int32"), (batch_size, 1))
            )
        elif n == "image_sizes":
            # Pixtral-style variable resolution: the true (H, W) of each image,
            # which must equal the fed pixel_values' spatial dims (non-batch, non-3).
            pv = next((s for nm, s, _ in specs if nm == "pixel_values"), None)
            hw = (
                [(spatial_default if d is None else d) for d in pv[1:] if d != 3][:2]
                if pv
                else [spatial_default, spatial_default]
            )
            feed[n] = ops.convert_to_tensor(
                np.tile(np.array(hw, "int32"), (batch_size, 1))
            )
        elif "pixel" in n:
            if len(sh) == 2:
                feed[n] = ops.ones((batch_size * n_patches, sh[1]))
            elif has_grid and len(sh) == 4:
                feed[n] = ops.ones([batch_size * n_patches, *sh[1:]])
            else:
                # Raw image: batch -> batch_size, dynamic spatial dims -> the model's
                # image_size (a fixed channel dim, e.g. 3, is kept as declared).
                shape = [
                    batch_size if i == 0 else (spatial_default if d is None else d)
                    for i, d in enumerate(sh)
                ]
                feed[n] = ops.ones(shape)
        elif dt.startswith("int"):
            feed[n] = ops.convert_to_tensor(
                np.zeros([batch_size if d is None else d for d in sh], dtype="int32")
            )
        else:
            feed[n] = ops.ones([batch_size if d is None else d for d in sh])
    return feed
