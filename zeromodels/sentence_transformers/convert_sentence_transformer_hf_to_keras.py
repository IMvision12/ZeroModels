from __future__ import annotations

from typing import Dict

import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors import safe_open

from zeromodels.conversion.exceptions import WeightMappingError
from zeromodels.conversion.weight_transfer_util import transfer_weights
from zeromodels.models.bert.convert_bert_hf_to_keras import transfer_bert_weights
from zeromodels.models.gemma3.convert_gemma3_hf_to_keras import (
    TEXT_MAPPING as GEMMA3_TEXT_MAPPING,
)
from zeromodels.models.gemma3.convert_gemma3_hf_to_keras import (
    normalize_keys as normalize_gemma3_keys,
)
from zeromodels.models.gemma4.convert_gemma4_hf_to_keras import (
    TEXT_MAP as GEMMA4_TEXT_MAP,
)
from zeromodels.models.mpnet.convert_mpnet_hf_to_keras import (
    normalize_hf_key,
    transfer_mpnet_weights,
)
from zeromodels.models.roberta.convert_roberta_hf_to_keras import (
    transfer_roberta_weights,
)
from zeromodels.models.xlm_roberta.convert_xlm_roberta_hf_to_keras import (
    transfer_xlm_roberta_weights,
)

WEIGHT_NAME_MAPPING = {
    "distilbert": {
        "distil_word_embeddings": "embeddings.word_embeddings",
        "distil_position_embeddings": "embeddings.position_embeddings",
        "distil_embeddings_norm": "embeddings.LayerNorm",
        "distil_layer_{index}/q_lin": "transformer.layer.{index}.attention.q_lin",
        "distil_layer_{index}/k_lin": "transformer.layer.{index}.attention.k_lin",
        "distil_layer_{index}/v_lin": "transformer.layer.{index}.attention.v_lin",
        "distil_layer_{index}/out_lin": "transformer.layer.{index}.attention.out_lin",
        "distil_layer_{index}/sa_layer_norm": "transformer.layer.{index}.sa_layer_norm",
        "distil_layer_{index}/ffn_lin1": "transformer.layer.{index}.ffn.lin1",
        "distil_layer_{index}/ffn_lin2": "transformer.layer.{index}.ffn.lin2",
        "distil_layer_{index}/output_layer_norm": "transformer.layer.{index}.output_layer_norm",
    },
    "albert": {
        "albert_word_embeddings": "embeddings.word_embeddings",
        "albert_position_embeddings": "embeddings.position_embeddings",
        "albert_token_type_embeddings": "embeddings.token_type_embeddings",
        "albert_embeddings_norm": "embeddings.LayerNorm",
        "albert_embedding_projection": "encoder.embedding_hidden_mapping_in",
        "albert_shared_block/query": "encoder.albert_layer_groups.0.albert_layers.0.attention.query",
        "albert_shared_block/key": "encoder.albert_layer_groups.0.albert_layers.0.attention.key",
        "albert_shared_block/value": "encoder.albert_layer_groups.0.albert_layers.0.attention.value",
        "albert_shared_block/attention_dense": "encoder.albert_layer_groups.0.albert_layers.0.attention.dense",
        "albert_shared_block/attention_layer_norm": "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm",
        "albert_shared_block/ffn": "encoder.albert_layer_groups.0.albert_layers.0.ffn",
        "albert_shared_block/ffn_output": "encoder.albert_layer_groups.0.albert_layers.0.ffn_output",
        "albert_shared_block/full_layer_norm": "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm",
    },
}

WEIGHT_SUFFIX_MAPPING = {
    "kernel": "weight",
    "embeddings": "weight",
    "gamma": "weight",
    "beta": "bias",
}


def transfer_sentence_transformer_weights(
    keras_model, hf_state_dict: Dict[str, np.ndarray]
) -> None:
    """Copy backbone (+ optional Dense projection) weights into ``keras_model``.

    Pooling and L2-normalize have no parameters. Unused HF pooler / MLM head
    tensors are skipped via the MPNet optional-weight rules.
    """
    kind = keras_model.backbone_type
    if kind in LAZY_BACKBONE_TRANSFERS:
        LAZY_BACKBONE_TRANSFERS[kind](keras_model, hf_state_dict)
        transfer_projection(keras_model, hf_state_dict)
        return
    hf = {}
    for key, value in hf_state_dict.items():
        for prefix in ("0.auto_model.", "auto_model.", "0.transformer."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        hf[normalize_hf_key(key)] = value
    if kind not in BACKBONE_TRANSFERS:
        raise ValueError(f"Unsupported sentence embedding backbone: {kind}")
    BACKBONE_TRANSFERS[kind](keras_model, hf)
    transfer_projection(keras_model, hf_state_dict)


def transfer_local_backbone(keras_model, hf):
    """Copy a DistilBERT / ALBERT encoder built by sentence_transformer_backbones."""
    kind = keras_model.backbone_type
    prefix = f"{kind}."
    names = {key.removeprefix(prefix): key for key in hf}
    mapping = WEIGHT_NAME_MAPPING[kind]
    for weight in keras_model.weights:
        if "/" not in weight.path:
            continue
        layer_path, suffix = weight.path.rsplit("/", 1)
        index = None
        if kind == "distilbert" and layer_path.startswith("distil_layer_"):
            block, component = layer_path.split("/", 1)
            index = int(block.removeprefix("distil_layer_"))
            layer_path = f"distil_layer_{{index}}/{component}"
        hf_name = mapping.get(layer_path)
        if hf_name is None:
            if layer_path.startswith(("distil_", "albert_")):
                raise WeightMappingError(weight.path, "WEIGHT_NAME_MAPPING entry")
            continue
        suffix = WEIGHT_SUFFIX_MAPPING.get(suffix, suffix)
        hf_name = f"{hf_name.format(index=index)}.{suffix}"
        if hf_name not in names:
            raise WeightMappingError(weight.path, hf_name)
        source = hf[names[hf_name]]
        if weight.path == "albert_embedding_projection/kernel":
            weight.assign(np.asarray(source).T)
        else:
            transfer_weights(weight.path, weight, source)


def transfer_gemma3_text(keras_model, hf):
    """Copy a Gemma 3 text encoder (EmbeddingGemma)."""
    state = normalize_gemma3_keys(hf)
    for weight in keras_model.weights:
        if weight.path.startswith(("projection/", "projection_hidden/")):
            continue
        name = weight.path.replace("/", ".")
        for old, new in GEMMA3_TEXT_MAPPING.items():
            name = name.replace(old, new)
        if name not in state:
            raise WeightMappingError(weight.path, name)
        transfer_weights(weight.path, weight, state[name])


# Applied before Gemma 4's own mapping: EmbeddingGemma 2 keeps the Per-Layer Embedding
# pieces in modules of their own (``ple`` and each layer's ``ple_block``).
EMBEDDING_GEMMA2_MAP = {
    "per_layer_model_projection.": "ple.per_layer_model_projection.",
    "per_layer_projection_norm.": "ple.per_layer_projection_norm.",
    ".per_layer_input_gate.": ".ple_block.per_layer_input_gate.",
    ".per_layer_projection.": ".ple_block.per_layer_projection.",
    ".post_per_layer_input_norm.": ".ple_block.post_per_layer_input_norm.",
    "encoder_layer_": "layers.",
    **GEMMA4_TEXT_MAP,
}


def transfer_embedding_gemma2(keras_model, hf_state_dict):
    """Copy the text encoder out of an EmbeddingGemma 2 checkpoint."""
    names = {key.removeprefix("model."): key for key in hf_state_dict.keys()}
    if any(name.startswith("language_model.") for name in names):
        # The full checkpoint; one of the bare text encoder has no such prefix.
        names = {
            name.removeprefix("language_model."): key
            for name, key in names.items()
            if name.startswith("language_model.")
        }
    for weight in keras_model.weights:
        if weight.path.startswith(("projection/", "projection_hidden/")):
            continue
        name = weight.path.replace("/", ".")
        for old, new in EMBEDDING_GEMMA2_MAP.items():
            name = name.replace(old, new)
        if name not in names:
            raise WeightMappingError(weight.path, name)
        tensor = np.asarray(hf_state_dict[names[name]])
        if weight.path == "embedding_projection/kernel":
            weight.assign(tensor.T)
        elif len(weight.shape) == 0:
            weight.assign(tensor)
        else:
            transfer_weights(weight.path, weight, tensor)


# backbone_type -> encoder weight transfer (with LAZY_BACKBONE_TRANSFERS, mirrors SENTENCE_TRANSFORMER_BACKBONES)
BACKBONE_TRANSFERS = {
    "mpnet": transfer_mpnet_weights,
    "bert": transfer_bert_weights,
    "roberta": transfer_roberta_weights,
    "xlm-roberta": transfer_xlm_roberta_weights,
    "distilbert": transfer_local_backbone,
    "albert": transfer_local_backbone,
    "gemma3_text": transfer_gemma3_text,
}

# These read single tensors from the checkpoint: most of an EmbeddingGemma 2 file is
# vision and audio weights that a text model has no use for.
LAZY_BACKBONE_TRANSFERS = {
    "embedding_gemma2": transfer_embedding_gemma2,
    "embedding_gemma2_text": transfer_embedding_gemma2,
}


def transfer_projection(keras_model, hf_state_dict):
    """Copy the optional Dense projections (separate ST modules) when present."""
    names = [
        name
        for name in ("projection_hidden", "projection")
        if any(w.path.startswith(f"{name}/") for w in keras_model.weights)
    ]
    if not names:
        return

    dense_states = getattr(keras_model, "_st_dense_states", [hf_state_dict])
    if len(dense_states) != len(names):
        raise ValueError(
            f"Expected {len(names)} Dense module checkpoint(s), got {len(dense_states)}"
        )
    for name, dense_state in zip(names, dense_states):
        tensors = {}
        for key, value in dense_state.items():
            if "auto_model" in key or ".layer." in key or key.startswith("embeddings."):
                continue
            if key.endswith(("linear.weight", "linear.bias")):
                tensors[key.rsplit(".", 1)[-1]] = np.asarray(value)
        for weight in keras_model.weights:
            if not weight.path.startswith(f"{name}/"):
                continue
            suffix = WEIGHT_SUFFIX_MAPPING.get(weight.name, weight.name)
            if suffix not in tensors:
                raise WeightMappingError(weight.path, f"*.linear.{suffix}")
            transfer_weights(weight.path, weight, tensors[suffix])


def load_dense_state_dict(hf_id, rel_path, *, token=None, revision=None):
    """Read the trained Dense module from its declared ST subdirectory."""
    if not rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
        raise ValueError(
            f"Unsafe Sentence Transformers Dense module path: {rel_path!r}"
        )
    try:
        path = hf_hub_download(
            hf_id, f"{rel_path}/model.safetensors", token=token, revision=revision
        )
    except EntryNotFoundError:
        path = hf_hub_download(
            hf_id, f"{rel_path}/pytorch_model.bin", token=token, revision=revision
        )
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        return {key: value.detach().cpu().numpy() for key, value in state.items()}
    with safe_open(path, framework="np") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def pooling_mode_from_config(pooling_cfg: dict) -> str:
    if pooling_cfg.get("pooling_mode_cls_token"):
        return "cls"
    if pooling_cfg.get("pooling_mode_max_tokens"):
        return "max"
    return "mean"


if __name__ == "__main__":
    import gc
    import os

    import keras
    import torch
    from transformers import AutoModel, AutoTokenizer

    from zeromodels.conversion.zm_config import write_zm_config
    from zeromodels.sentence_transformers import (
        ZMSentenceTransformer,
        ZMSentenceTransformerTokenizer,
    )

    HF_TOKEN = os.environ.get("HF_TOKEN")
    VARIANTS = {
        "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
    }

    texts = [
        "A man is eating food.",
        "A man is eating a piece of bread.",
        "The weather is lovely today.",
    ]

    for variant, hf_id in VARIANTS.items():
        print(f"\n{'=' * 60}\nConverting: {variant}  <-  {hf_id}\n{'=' * 60}")

        keras_model = ZMSentenceTransformer.from_hf(hf_id)
        tok = ZMSentenceTransformerTokenizer.from_hf(
            hf_id, max_seq_len=keras_model.max_seq_len
        )
        k_inputs = tok(texts)
        k_emb = keras.ops.convert_to_numpy(
            keras_model(k_inputs, training=False)["embeddings"]
        )

        # Reference: transformers backbone + mean pool + L2 (matches ST default).
        hf_tok = AutoTokenizer.from_pretrained(hf_id, token=HF_TOKEN)
        hf_enc = AutoModel.from_pretrained(hf_id, token=HF_TOKEN).eval()
        enc = hf_tok(
            texts,
            padding=True,
            truncation=True,
            max_length=keras_model.max_seq_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = hf_enc(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(1)
            counts = mask.sum(1).clamp(min=1e-9)
            pooled = summed / counts
            ref = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()

        diff = float(np.abs(k_emb - ref).max())
        cos = float(np.sum(k_emb * ref, axis=-1).mean())
        print(f"  max abs diff vs mean-pool+L2 reference: {diff:.3e}")
        print(f"  mean cosine(keras, ref): {cos:.6f}")
        if diff > 1e-3:
            raise ValueError(f"{variant}: parity failed (diff={diff})")

        dest = variant
        os.makedirs(dest, exist_ok=True)
        out_path = os.path.join(dest, "model.weights.h5")
        keras_model.save_weights(out_path)
        write_zm_config(
            dest,
            ZMSentenceTransformer,
            variant,
            keras_model.config,
            weights_filename="model.weights.h5",
        )
        print(f"  Saved -> {dest}/ (model.weights.h5 + zm_config.json)")

        del keras_model, hf_enc
        keras.backend.clear_session()
        gc.collect()
