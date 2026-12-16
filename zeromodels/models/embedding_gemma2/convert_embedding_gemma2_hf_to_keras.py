import numpy as np
from tqdm import tqdm

from zeromodels.conversion.exceptions import WeightMappingError
from zeromodels.conversion.weight_transfer_util import transfer_weights
from zeromodels.models.gemma4.convert_gemma4_hf_to_keras import (
    TEXT_MAP,
    resolve_hf_name,
)

# Applied before Gemma 4's own text mapping: the Per-Layer Embedding pieces sit in
# their own modules here (``ple`` and each layer's ``ple_block``).
PLE_MAP = {
    "per_layer_model_projection.": "ple.per_layer_model_projection.",
    "per_layer_projection_norm.": "ple.per_layer_projection_norm.",
    ".per_layer_input_gate.": ".ple_block.per_layer_input_gate.",
    ".per_layer_projection.": ".ple_block.per_layer_projection.",
    ".post_per_layer_input_norm.": ".ple_block.post_per_layer_input_norm.",
    "encoder_layer_": "layers.",
}


def hf_name_for(keras_path):
    """The checkpoint tensor a Keras weight is read from."""
    for fusion in ("vision_fusion/", "audio_fusion/"):
        if keras_path.startswith(fusion):
            # The towers are Gemma 4's, names included.
            return resolve_hf_name(keras_path[len(fusion) :], nested=True)
    name = keras_path.replace("/", ".")
    for old, new in {**PLE_MAP, **TEXT_MAP}.items():
        name = name.replace(old, new)
    return "language_model." + name


def transfer_embedding_gemma2_weights(keras_model, hf_state_dict):
    state = {k.removeprefix("model."): k for k in hf_state_dict.keys()}
    if not any(k.startswith("language_model.") for k in state):
        # A checkpoint of the bare text encoder has no submodule prefix.
        state = {f"language_model.{k}": v for k, v in state.items()}

    for weight in tqdm(keras_model.weights, desc="Transferring weights to Keras"):
        name = hf_name_for(weight.path)
        if name not in state:
            raise WeightMappingError(weight.path, name)
        tensor = np.asarray(hf_state_dict[state[name]])
        if weight.path.endswith("depthwise_conv1d_kernel"):
            weight.assign(np.transpose(tensor, (2, 0, 1)))
        elif weight.path.endswith("embedding_projection/kernel"):
            weight.assign(tensor.T)
        elif len(weight.shape) == 0 or weight.path.endswith("position_embedding_table"):
            weight.assign(tensor)
        else:
            transfer_weights(weight.path, weight, tensor)
