import contextlib
import inspect
import warnings

import keras
from keras import layers

from zeromodels.base import BaseModel
from zeromodels.base.base_mixin import build_dtype_scope

from .quant_config import resolve_config
from .quantized_layers import (
    QuantizedDense,
    QuantizedEinsumDense,
    QuantizedEmbedding,
    QuantizedExperts,
)

QUANTIZED_LAYERS = (
    QuantizedDense,
    QuantizedEinsumDense,
    QuantizedEmbedding,
    QuantizedExperts,
)


def quantize_model(model, config="int8", group_size=32, in_place=False):
    """In-place weight-only int8 / int4 / fp8 / mxfp4 quantization of a model.

    Walks the layer tree and swaps every eligible built ``keras.layers.Dense``
    for a :class:`QuantizedDense` and ``keras.layers.Embedding`` for a
    :class:`QuantizedEmbedding`, freeing the float weights. Activations stay
    float (weight-only), so it is backend-agnostic and needs no special kernels.

    Args:
        model: A built model (weights already loaded).
        config: A :class:`QuantizationConfig`, a bare mode (``"int8"`` /
            ``"int4"`` / ``"fp8"`` / ``"mxfp4"``), or a named scheme
            (``"int4-g128"``, ...). The config controls per-layer precision,
            skipped layers, and whether embeddings are quantized. ``"mxfp4"``
            (OCP 4-bit float, the format GPT-OSS ships) needs each quantized
            kernel's contracting dim to be a multiple of 32.
        group_size: int4 block size when ``config`` is a bare mode string.
        in_place: Quantize a functional model itself instead of a copy, so the
            float weights are never held twice. Defaults to ``False``.
            Subclassed models are always quantized in place.

    Returns:
        The model, quantized. A functional model (every zeromodels model) returns
        a NEW model of the same class and leaves the original in float, unless
        ``in_place``: use the return value. The resolved
        :class:`QuantizationConfig` is stored as ``model._quantization_config``.
    """
    config = resolve_config(config, group_size)
    if _is_functional(model):
        model = quantize_functional(model, config, in_place=in_place)
    else:
        _quantize_layer(model, config, "")
    model._quantization_config = config
    return model


def quantize_skeleton(model, config="int8", group_size=32):
    """Swap **unbuilt** ``Dense`` / ``Embedding`` for unbuilt quantized layers.

    Run this on a freshly constructed (not-yet-built) subclassed model, then do
    one forward: the layers build **integer** storage directly, so the full float
    model is never materialized (the transformers "replace on the meta device,
    quantize on load" idea). Load the quantized weights afterwards. This is the
    no-float path that lets a checkpoint larger than RAM be loaded quantized.
    """
    config = resolve_config(config, group_size)
    if _is_functional(model):
        raise ValueError(
            "quantize_skeleton is for unbuilt subclassed models; functional graphs "
            "build eagerly. Use quantize_model on the built functional model."
        )
    _skeleton_layer(model, config, "")
    model._quantization_config = config
    return model


def _skeleton_layer(layer, config, path):
    quant = (QuantizedDense, QuantizedEinsumDense, QuantizedEmbedding, QuantizedExperts)
    for name, value in list(_named_children(layer).items()):
        if name.startswith("_") or isinstance(value, quant):
            continue
        child_path = _child_path(path, value, name)
        if isinstance(value, layers.Dense) and not value.built:
            mode = config.mode_for(child_path)
            if mode is not None:
                _swap(
                    layer,
                    name,
                    value,
                    QuantizedDense(
                        value.units,
                        mode=mode,
                        use_bias=value.use_bias,
                        group_size=config.group_size,
                        activation=value.activation,
                        name=value.name,
                    ),
                )
        elif isinstance(value, layers.Embedding) and not value.built:
            if config.quantize_embeddings and config.mode_for(child_path) is not None:
                _swap(
                    layer,
                    name,
                    value,
                    QuantizedEmbedding(
                        value.input_dim, value.output_dim, name=value.name
                    ),
                )
        elif _is_experts_skeleton(value) and not value.built:
            mode = config.mode_for(child_path)
            if mode is not None:
                _swap(
                    layer,
                    name,
                    value,
                    QuantizedExperts(
                        value.num_experts,
                        value.embed_dim,
                        value.mlp_dim,
                        mode=mode,
                        group_size=config.group_size,
                        activation=_expert_activation(value),
                        source_class=keras.saving.get_registered_name(type(value)),
                        name=value.name,
                    ),
                )
        elif isinstance(value, layers.Layer):
            _skeleton_layer(value, config, child_path)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, layers.Layer):
                    _skeleton_layer(item, config, _child_path(path, item, name))


def _walk_layers(layer):
    yield layer
    for name, value in _named_children(layer).items():
        if name.startswith("_"):
            continue
        if isinstance(value, layers.Layer):
            yield from _walk_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, layers.Layer):
                    yield from _walk_layers(item)


@contextlib.contextmanager
def _floats_loading(model):
    touched = [
        layer
        for layer in _walk_layers(model)
        if isinstance(layer, (QuantizedDense, QuantizedEmbedding, QuantizedExperts))
    ]
    for layer in touched:
        layer._loading = True
    try:
        yield
    finally:
        for layer in touched:
            layer._loading = False


def quantize_and_load(model, config, transfer_fn, state_dict, group_size=32):
    """No-float quantized load: stream a float checkpoint straight into int storage.

    Builds an integer skeleton (:func:`quantize_skeleton`) on the **unbuilt**
    subclassed ``model``, then runs the model's own ``transfer_fn``, but with the
    quantized layers surfacing float proxies, so each source tensor is quantized
    into int storage as it is assigned and the full float model is never built.
    Dense and Embedding weights are quantized; layers the skeleton leaves float
    (e.g. ``EinsumDense`` / MoE experts, the skipped head) load as float.

    Args:
        model: A freshly constructed (unbuilt) subclassed model.
        config: A :class:`QuantizationConfig`, mode, or scheme.
        transfer_fn: The model's weight-transfer callable
            ``(model, state_dict) -> None`` (e.g. ``cls.transfer_from_hf``). It
            must build the model if unbuilt and iterate ``model.weights`` (the
            standard zeromodels converter pattern).
        state_dict: The flat ``{name: array}`` source checkpoint.
        group_size: int4 block size when ``config`` is a bare mode string.

    Returns:
        The model, quantized in place, with ``model._quantization_config`` set.
    """
    config = resolve_config(config, group_size)
    quantize_skeleton(model, config, group_size)
    with _floats_loading(model):
        transfer_fn(model, state_dict)
    unfilled = [
        layer.name
        for layer in _walk_layers(model)
        if isinstance(layer, (QuantizedDense, QuantizedEmbedding, QuantizedExperts))
        and layer.built
        and not getattr(layer, "_loaded", False)
    ]
    if unfilled:
        raise RuntimeError(
            "No-float quantized load left quantized layers unfilled "
            f"({unfilled[:5]}{'...' if len(unfilled) > 5 else ''}): this model's "
            "converter does not assign all weights through model.weights, so the "
            "float proxies for these layers were never written. A subclassed model "
            "must build and iterate model.weights in its converter to be loadable "
            "in quantized form."
        )
    model._quantization_config = config
    return model


def dequantize_model(model):
    """Revert a quantized model back to float layers.

    Reverses ``QuantizedDense`` / ``QuantizedEinsumDense`` / ``QuantizedEmbedding``
    and rebuilds a fused-expert bank as its original ``...Experts`` class (via the
    ``source_class`` recorded at quantization time). Subclassed models are reverted
    in place; functional models return a NEW model of the same class. An expert bank whose
    source class can't be resolved is left quantized (it still runs correctly) with
    a warning.
    """
    if _is_functional(model):
        return _dequantize_functional(model)
    _dequantize_layer(model)
    model._quantization_config = None
    return model


def _named_children(layer):
    items = dict(vars(layer))
    modules = getattr(layer, "_modules", None)
    if modules:
        for k, v in modules.items():
            items.setdefault(k, v)
    return items


def _child_path(path, value, name):
    leaf = getattr(value, "name", None) or name
    return f"{path}/{leaf}" if path else leaf


def _is_fused_experts(layer):
    # A BUILT fused-expert bank whose layout QuantizedExperts actually replicates:
    # gate_up_proj (E, 2I, H) with CONTIGUOUS gate|up halves, down_proj (E, H, I),
    # no per-expert bias, and a call(hidden_states, routing_weights) signature
    # (Qwen/Mixtral/Gemma/DeepSeek/GLM/MiniMax). The shape check is decisive: it
    # rejects GPT-OSS ((E, H, 2I) / (E, I, H), interleaved + clamped SiLU + biases:
    # use the mxfp4 GptOssMXFP4Experts swap instead) and Llama4 (same transposed
    # layout, and its call(scaled_inputs) scales the input, not the output). A
    # mismatched bank is left float rather than silently mis-quantized.
    if not (
        hasattr(layer, "gate_up_proj")
        and hasattr(layer, "down_proj")
        and hasattr(layer, "num_experts")
        and getattr(layer, "built", False)
    ):
        return False
    if not _has_routed_experts_call(layer):
        return False
    e, i, h = layer.num_experts, layer.mlp_dim, layer.embed_dim
    gate_up = tuple(int(d) for d in layer.gate_up_proj.shape)
    down = tuple(int(d) for d in layer.down_proj.shape)
    return gate_up == (e, 2 * i, h) and down == (e, h, i)


def _has_routed_experts_call(layer):
    # QuantizedExperts.call(hidden_states, routing_weights). A bank without a
    # ``routing_weights`` parameter (Llama4's call(scaled_inputs), or a clamped
    # gated-SiLU bank carrying per-expert biases like GPT-OSS) is not replicated.
    if not (
        hasattr(layer, "num_experts")
        and hasattr(layer, "embed_dim")
        and hasattr(layer, "mlp_dim")
    ):
        return False
    if hasattr(layer, "gate_up_proj_bias") or hasattr(layer, "down_proj_bias"):
        return False  # biased banks (GPT-OSS) use the dedicated mxfp4 expert swap
    return "routing_weights" in inspect.signature(layer.call).parameters


def _is_experts_skeleton(layer):
    # The UNBUILT counterpart of _is_fused_experts: gate_up_proj / down_proj don't
    # exist yet, so the (E, 2I, H) shape can't be checked; gate on the same call
    # signature + no-bias markers, which already exclude Llama4 (no routing_weights)
    # and GPT-OSS (carries gate_up_proj_bias / down_proj_bias, and its clamped
    # gated-SiLU is set up in __init__ via self.limit). Also excludes the MoE
    # wrapper (call(hidden_states), no routing_weights) and an already-quantized bank.
    return (
        not isinstance(layer, QuantizedExperts)
        and not hasattr(layer, "limit")
        and _has_routed_experts_call(layer)
    )


def _expert_activation(layer):
    return "gelu" if "gemma" in type(layer).__name__.lower() else "silu"


def _swap(parent, name, old, new):
    # Tracker locks state after build; unlock to drop the old layer and register
    # the new one, then restore the PRIOR lock state. Preserving it matters for
    # the skeleton path: an unbuilt parent (e.g. an MoE block that adds its own
    # router weight in build()) is still unlocked, and re-locking here would break
    # its later build(). A built parent is re-locked, as keras expects.
    locked = parent._tracker.locked
    parent._tracker.unlock()
    parent._tracker.untrack(old)
    setattr(parent, name, new)
    if locked:
        parent._tracker.lock()


@contextlib.contextmanager
def _build_scope(target_path):
    # Recreate the name-scope stack so a layer built OUTSIDE a forward pass (the
    # in-place swap) gets the SAME weight paths it would get if built during its
    # parent's call. Without this, swapped layers lose their parent prefix: all
    # `block_*/q` collapse to bare `q`, which collides in the sharded
    # `.weights.json` format and desyncs the saved model from a skeleton reload
    # (the skeleton builds during a forward, so it keeps the full path).
    parent = target_path.rsplit("/", 1)[0] if target_path and "/" in target_path else ""
    if not parent:
        yield
        return
    from keras.src.backend.common.name_scope import name_scope

    grandparent, leaf = parent.rsplit("/", 1) if "/" in parent else ("", parent)
    with name_scope(leaf, override_parent=grandparent or None):
        yield


def _swap_to_quantized_dense(parent, name, dense, mode, group_size):
    # Attach the (unbuilt) quantized layer, THEN build it within the original
    # layer's name scope, so its weights take the full graph path
    # (parent/.../name/kernel), matching the skeleton path and keeping save/load
    # consistent. (Building standalone would give bare, collision-prone paths.)
    in_dim = int(dense.kernel.shape[0])
    target_path = dense.path
    quantized = QuantizedDense(
        dense.units,
        mode=mode,
        use_bias=dense.use_bias,
        group_size=group_size,
        activation=dense.activation,
        name=dense.name,
    )
    _swap(parent, name, dense, quantized)
    with _build_scope(target_path):
        quantized.build((None, in_dim))
    q, scale = quantized.quantizer.quantize(dense.kernel, axis=0)
    quantized.kernel.assign(q)
    quantized.scale.assign(scale)
    if dense.use_bias:
        quantized.bias.assign(dense.bias)


def _swap_to_quantized_embedding(parent, name, embedding):
    target_path = embedding.path
    quantized = QuantizedEmbedding(
        embedding.input_dim, embedding.output_dim, name=embedding.name
    )
    _swap(parent, name, embedding, quantized)
    with _build_scope(target_path):
        quantized.build()
    q, scale = quantized.quantizer.quantize(embedding.embeddings, axis=1)
    quantized.quantized_embeddings.assign(q)
    quantized.scale.assign(scale)


def _quantize_layer(layer, config, path):
    for name, value in list(_named_children(layer).items()):
        if name.startswith("_"):
            continue
        if isinstance(
            value,
            (
                QuantizedDense,
                QuantizedEinsumDense,
                QuantizedEmbedding,
                QuantizedExperts,
            ),
        ):
            continue
        child_path = _child_path(path, value, name)
        if isinstance(value, layers.Dense) and value.built:
            mode = config.mode_for(child_path)
            if mode is not None:
                _swap_to_quantized_dense(layer, name, value, mode, config.group_size)
        elif isinstance(value, layers.EinsumDense) and value.built:
            mode = config.mode_for(child_path)
            if mode is not None:
                with _build_scope(value.path):
                    quantized = QuantizedEinsumDense.from_einsum_dense(
                        value, mode, config.group_size
                    )
                _swap(layer, name, value, quantized)
        elif isinstance(value, layers.Embedding) and value.built:
            if config.quantize_embeddings and config.mode_for(child_path) is not None:
                _swap_to_quantized_embedding(layer, name, value)
        elif _is_fused_experts(value):
            mode = config.mode_for(child_path)
            if mode is not None:
                with _build_scope(value.path):
                    quantized = QuantizedExperts.from_experts(
                        value, mode, config.group_size, _expert_activation(value)
                    )
                _swap(layer, name, value, quantized)
        elif isinstance(value, layers.Layer):
            _quantize_layer(value, config, child_path)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, (layers.Dense, layers.Embedding)) and item.built:
                    warnings.warn(
                        f"Not quantizing {type(item).__name__} '{item.name}' held "
                        f"in list '{name}' (list-element swap unsupported); store "
                        f"it as a direct attribute to quantize it.",
                        stacklevel=2,
                    )
                elif isinstance(item, layers.Layer):
                    _quantize_layer(item, config, _child_path(path, item, name))


def _dequantize_layer(layer):
    for name, value in list(_named_children(layer).items()):
        if name.startswith("_"):
            continue
        if isinstance(value, QuantizedDense):
            _swap(layer, name, value, value.to_dense())
        elif isinstance(value, QuantizedEmbedding):
            _swap(layer, name, value, value.to_embedding())
        elif isinstance(value, QuantizedEinsumDense):
            _swap(layer, name, value, value.to_einsum_dense())
        elif isinstance(value, QuantizedExperts):
            revived = value.to_experts()
            if revived is not None:
                _swap(layer, name, value, revived)
            else:
                warnings.warn(
                    f"Left expert bank '{value.name}' quantized on dequantize: its "
                    f"source class ({value.source_class!r}) is unknown, so the float "
                    f"bank can't be rebuilt. It still runs correctly as-is.",
                    stacklevel=2,
                )
        elif isinstance(value, layers.Layer):
            _dequantize_layer(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, layers.Layer):
                    _dequantize_layer(item)


def _is_functional(model):
    if isinstance(model, BaseModel):
        return True
    try:
        from keras.src.models.functional import Functional

        return isinstance(model, Functional)
    except Exception:
        return False


def _sublayers(layer):
    # Every distinct layer below (and including) ``layer``: attributes, lists, and
    # the graph nodes of functional models, which need not be attributes.
    seen, stack = set(), [layer]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        children = list(current.layers) if _is_functional(current) else []
        for name, value in _named_children(current).items():
            if name.startswith("_"):
                continue
            children.extend(value if isinstance(value, (list, tuple)) else [value])
        stack.extend(c for c in children if isinstance(c, layers.Layer))


def _copy_functional(model):
    # A new functional model with the same class, weights and dtypes.
    if isinstance(model, BaseModel):
        # Rebuilding from the config, unlike keras.models.clone_model, keeps the class
        # (so ``generate`` and friends) and runs the model's own weight creation.
        with build_dtype_scope(model.dtype_policy):
            copy = type(model).from_config(model.get_config())
        for name in ("_attn_implementation", "generate_args"):
            if name in vars(model):
                setattr(copy, name, vars(model)[name])
    else:

        def clone_fn(layer):
            if _is_functional(layer):
                return _copy_functional(layer)
            try:
                return layer.__class__.from_config(layer.get_config())
            except Exception:
                # Un-cloneable layer (e.g. a python-lambda Lambda): these are
                # stateless ops, so share the instance with the source graph.
                return layer

        copy = keras.models.clone_model(model, clone_function=clone_fn)
    source, target = model.weights, copy.weights
    if [tuple(w.shape) for w in source] != [tuple(w.shape) for w in target]:
        raise ValueError(
            f"Could not copy functional model '{model.name}': its copy has different "
            f"weights ({len(target)} instead of {len(source)})."
        )
    for old, new in zip(source, target):
        if new is not old:
            new.assign(old)
    return copy


def _become(layer, new):
    # Turn ``layer`` into ``new`` while keeping its identity. The graph, the model's
    # attributes and tied heads all refer to a layer by identity, so a node of a
    # functional graph can be exchanged this way without rewiring any of them.
    state = dict(vars(new))
    for name in ("build", "quantize"):
        state.pop(name, None)  # keras' per-instance wrappers, bound to ``new``
    for name in ("_inbound_nodes", "_outbound_nodes"):
        # Move the nodes, not their list: keras' lists hold on to the old variables.
        state[name].extend(vars(layer)[name])
    vars(layer).clear()
    layer.__class__ = type(new)
    vars(layer).update(state)


def _drop_stale_torch_params(model):
    # On torch every layer also lists its variables' tensors as module parameters.
    # Rebuild those lists, which would otherwise keep the replaced weights alive.
    for layer in _sublayers(model):
        if "_torch_params" in _named_children(layer):
            layer._track_variables()


def _quantized_node(layer, config):
    # The quantized version of a layer used directly as a graph node, or None.
    if not layer.built or isinstance(layer, QUANTIZED_LAYERS):
        return None
    mode = config.mode_for(layer.name)
    if mode is None:
        return None
    with _build_scope(layer.path):
        if isinstance(layer, layers.Dense):
            return QuantizedDense.from_dense(layer, mode, config.group_size)
        if isinstance(layer, layers.EinsumDense):
            return QuantizedEinsumDense.from_einsum_dense(
                layer, mode, config.group_size
            )
        if isinstance(layer, layers.Embedding) and config.quantize_embeddings:
            return QuantizedEmbedding.from_embedding(layer)
    return None


def quantize_functional(model, config="int8", group_size=32, in_place=False):
    """Quantize a functional model, including its nested functional sub-models.

    The eligible layers that are nodes of a graph are exchanged without touching the
    graph; those nested inside custom blocks (attention, MLP, ...) are swapped as in
    any other model.

    Returns a NEW model of the same class, or ``model`` itself when ``in_place``.
    """
    config = resolve_config(config, group_size)
    if not in_place:
        model = _copy_functional(model)
    with build_dtype_scope(model.dtype_policy):
        graphs = [layer for layer in _sublayers(model) if _is_functional(layer)]
        nodes = {id(node): node for graph in graphs for node in graph.layers}
        for node in nodes.values():
            quantized = _quantized_node(node, config)
            if quantized is not None:
                _become(node, quantized)
        for node in nodes.values():
            if not isinstance(node, QUANTIZED_LAYERS):
                _quantize_layer(node, config, node.name)
        # Layers the model holds outside its graph, such as a generation-only head.
        _quantize_layer(model, config, "")
    _drop_stale_torch_params(model)
    # Compiled generation steps were traced with the float weights.
    for name in ("_generate_functions", "_decode_functions"):
        vars(model).pop(name, None)
    model._quantization_config = config
    return model


def _dequantize_functional(model):
    model = _copy_functional(model)
    revert = {
        QuantizedDense: "to_dense",
        QuantizedEinsumDense: "to_einsum_dense",
        QuantizedEmbedding: "to_embedding",
    }
    with build_dtype_scope(model.dtype_policy):
        graphs = [layer for layer in _sublayers(model) if _is_functional(layer)]
        nodes = {id(node): node for graph in graphs for node in graph.layers}
        for node in nodes.values():
            if type(node) in revert:
                _become(node, getattr(node, revert[type(node)])())
        for node in nodes.values():
            _dequantize_layer(node)
        _dequantize_layer(model)
    _drop_stale_torch_params(model)
    model._quantization_config = None
    return model
