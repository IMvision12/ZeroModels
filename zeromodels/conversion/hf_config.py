"""Read ``config.json`` files of all ages the same way."""


def flat_rope_config(config):
    """``config`` with its rope settings where the ``config_from_hf`` methods look.

    Transformers 5 writes them all into ``rope_parameters``. Before that, ``rope_theta``
    was a key of its own and the scaling was in ``rope_scaling``. A method that only
    knows the old keys would build a newer checkpoint with its default ``rope_theta``,
    which gives wrong output and no error. Nested configs (``text_config``, ...) are
    treated the same. Keys that are already there stay as they are.
    """
    config = {
        key: flat_rope_config(value) if isinstance(value, dict) else value
        for key, value in config.items()
    }
    rope = config.get("rope_parameters")
    if isinstance(rope, dict):
        # Gemma 3 has one set for each kind of layer.
        rope = rope.get("full_attention", rope)
        if config.get("rope_theta") is None and "rope_theta" in rope:
            config["rope_theta"] = rope["rope_theta"]
        if config.get("rope_scaling") is None and "rope_type" in rope:
            config["rope_scaling"] = rope
    return config
