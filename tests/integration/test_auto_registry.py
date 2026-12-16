"""Offline consistency checks for the AutoZM* loader tables.

The AutoZM* classes resolve a repo's model_type through the committed, hand-maintained
tables in ``zeromodels/auto/auto_mapping_names.py`` (transformers' ``MODEL_MAPPING_NAMES``
pattern). Those tables can drift from the code -- a renamed class leaves a dangling entry, a
new model is never added -- so this guards them offline (no network / no ``from_weights``,
which the integration suite never exercises). Registry-driven, not per-model, so it stays a
single file rather than a parametrized matrix entry.
"""

import inspect
from pathlib import Path

import pytest

import zeromodels as zm
from zeromodels.auto import auto_factory as A
from zeromodels.auto import auto_mapping_names as names

# Task taxonomy + model iteration for the code<->tables consistency checks. These live in
# the test (which verifies the hand-maintained tables against the code), not in the factory
# (which is purely table-driven and does no model introspection).
_TASK_NORMALIZE = {
    "ForObjectDetection": "Detect",
    "DptDepthEstimation": "DepthEstimation",
    "DptSemanticSegment": "SemanticSegment",
    "DptDensePredict": "DensePredict",
    "UnifiedTextGenerate": "TextGenerate",
    "SentenceTransformer": "Model",
}
_TASK_SUFFIXES = sorted(
    {
        "ConditionalGenerate",
        "UnifiedTextGenerate",
        "TextGenerate",
        "ZeroShotClassify",
        "ImageClassify",
        "SequenceClassify",
        "TokenClassify",
        "AudioClassify",
        "NextSentencePredict",
        "SemanticSegment",
        "InstanceSegment",
        "PanopticSegment",
        "UniversalSegment",
        "TextToImage",
        "ImageToImage",
        "DptDepthEstimation",
        "DptSemanticSegment",
        "DptDensePredict",
        "DepthEstimation",
        "DensePredict",
        "MaskedLM",
        "MultipleChoice",
        "QnA",
        "CTC",
        "Detect",
        "Segment",
        "Generate",
        "ForObjectDetection",
        "ImageEmbed",
        "TextEmbed",
        "TextModel",
        "VisionModel",
        "EncoderModel",
        "SentenceTransformer",
        "Model",
    },
    key=len,
    reverse=True,
)


# One class serving several task tables: ZMDiffusion is the backbone, the text-to-image
# and the image-to-image class of every diffusion family (the family is the model_type);
# ZMSentenceTransformer is both the backbone and the text-embedding class.
_MULTI_TASK_CLASSES = {
    "ZMDiffusion": {"Model", "TextToImage", "ImageToImage"},
    "ZMSentenceTransformer": {"Model", "TextEmbed"},
}


def _task_of(class_name):
    for suffix in _TASK_SUFFIXES:
        if class_name.endswith(suffix):
            return _TASK_NORMALIZE.get(suffix, suffix)
    return None


def _hf_types(cls):
    hf = getattr(cls, "HF_MODEL_TYPE", None)
    if hf is None:
        return ()
    return (hf,) if isinstance(hf, str) else tuple(hf)


def _iter_model_classes():
    import zeromodels.diffusers as diffusers
    import zeromodels.models as models
    import zeromodels.sentence_transformers as sentence_transformers
    from zeromodels.base.base_model import BaseModel

    seen = set()
    for namespace in (models, sentence_transformers, diffusers):
        packages = [namespace]
        packages.extend(
            getattr(namespace, family)
            for family in sorted(n for n in dir(namespace) if not n.startswith("_"))
        )
        for package in packages:
            for name in getattr(package, "__all__", []):
                obj = getattr(package, name, None)
                if (
                    inspect.isclass(obj)
                    and issubclass(obj, BaseModel)
                    and obj not in seen
                ):
                    seen.add(obj)
                    # Compatibility aliases are not separate model classes.
                    yield obj.__name__, obj


def test_top_level_and_task_autos_exported():
    for name in (
        "AutoZModel",
        "AutoZMConfig",
        "AutoZMTokenizer",
        "AutoZMProcessor",
        "AutoZMImageProcessor",
    ):
        assert hasattr(zm, name), f"zeromodels.{name} missing"
    for name in (
        "AutoZModel",
        "AutoZMDetect",
        "AutoZMImageClassify",
        "AutoZMTextGenerate",
        "AutoZMConditionalGenerate",
        "AutoZMSemanticSegment",
    ):
        assert isinstance(getattr(zm.auto, name), type), (
            f"zeromodels.auto.{name} missing"
        )


def test_no_transformers_name_collision():
    for name in (
        "AutoModel",
        "AutoConfig",
        "AutoTokenizer",
        "AutoProcessor",
        "AutoImageProcessor",
    ):
        assert not hasattr(zm, name), (
            f"zeromodels.{name} would collide with transformers"
        )


@pytest.mark.parametrize(
    "auto_name,model_type,expected_cls",
    [
        ("AutoZModel", "bert", "BertModel"),
        ("AutoZModel", "clip", "CLIPModel"),
        ("AutoZMDetect", "detr", "DETRDetect"),
        ("AutoZMImageClassify", "resnet", "ResNetImageClassify"),
        # Versioned families are disambiguated by the distinct config model_type.
        ("AutoZModel", "deberta_v2", "DebertaV2Model"),
        ("AutoZModel", "deberta_v3", "DebertaV3Model"),
        ("AutoZModel", "sentence_transformer", "ZMSentenceTransformer"),
    ],
)
def test_key_resolutions(auto_name, model_type, expected_cls):
    auto = getattr(zm.auto, auto_name)
    resolved = auto.mapping().get(model_type)
    assert resolved is not None, f"{auto_name} has no entry for {model_type!r}"
    assert resolved.__name__ == expected_cls


@pytest.mark.parametrize(
    "auto_name,model_type,expected_cls",
    [
        # Llama 2/3 and DepthAnything v1/v2 genuinely share one config model_type;
        # the table's committed entry is the newer class (overridable via register()).
        # LlamaModel reads either config (rope_scaling absent -> Llama 2), so it is a
        # true superset, not just a default.
        ("AutoZModel", "llama", "LlamaModel"),
        ("AutoZMTextGenerate", "llama", "LlamaTextGenerate"),
        ("AutoZModel", "depth_anything", "DepthAnythingV2Model"),
    ],
)
def test_collision_defaults(auto_name, model_type, expected_cls):
    assert getattr(zm.auto, auto_name).mapping()[model_type].__name__ == expected_cls


def test_hf_alias_resolves_and_ambiguous_raises():
    assert zm.AutoZModel._resolve("xlm-roberta", "hf").__name__ == "XLMRobertaModel"
    # Genuinely-ambiguous HF model_types (no single class loads either checkpoint) must
    # raise "load the concrete class", not silently pick one.
    for ambiguous in ("deberta-v2", "gemma4", "qwen3_5"):
        with pytest.raises(ValueError, match="ambiguous"):
            zm.AutoZModel._resolve(ambiguous, "hf")


def test_no_key_in_both_single_and_ambiguous():
    """A model_type belongs in EXACTLY ONE of a task's single table (an unambiguous
    default) or AMBIGUOUS_HF_TYPES (raise). In both, `_resolve` returns the single entry
    FIRST and the ambiguity raise is dead code -- the trap behind the silent wrong-class
    loads (llama loaded as Llama 2; gemma4/qwen3_5 as their multimodal sibling)."""
    dead = []
    for task, ambiguous in names.AMBIGUOUS_HF_TYPES.items():
        single = names.MODEL_TASK_MAPPING_NAMES.get(task, {})
        for model_type in ambiguous:
            if model_type in single:
                dead.append(f"{task}/{model_type} (single -> {single[model_type]})")
    assert not dead, (
        "model_type(s) in BOTH the single table and AMBIGUOUS_HF_TYPES for a task; the "
        "single entry shadows the ambiguity raise (dead guard). Put it in exactly one: "
        f"{dead}"
    )


def test_preprocessor_and_config_registries():
    assert zm.AutoZMConfig.for_model_type("detr").__name__ == "DetrConfig"
    assert zm.AutoZMTokenizer.mapping()["bert"].__name__ == "BertTokenizer"
    assert zm.AutoZMTokenizer.mapping()["sentence_transformer"].__name__ == (
        "ZMSentenceTransformerTokenizer"
    )
    assert zm.AutoZMImageProcessor.mapping()["detr"].__name__ == "DETRImageProcessor"
    assert zm.AutoZMProcessor.mapping()["clip"].__name__ == "CLIPProcessor"


# model_types that legitimately have NO typed config (config-less models). Empty
# today: every model_type resolvable via a model table also has a config, so
# AutoZMConfig succeeds wherever AutoZM*.from_weights does. Add a key here (with a
# reason) only if a genuinely config-less model is introduced.
_CONFIG_COVERAGE_EXEMPT: set = set()


def test_config_covers_every_model_type():
    """Every model_type in a model task table is also in CONFIG_MAPPING_NAMES, so
    AutoZMConfig.for_model_type resolves wherever AutoZM*.from_weights does. ZOO-7:
    dfine / xlm-roberta / glm_moe_dsa / llama4_text / gemma4_unified_text / sam2_video
    were registered in every model table but missing from the config table (their
    config class existed, just unmapped under the alias key)."""
    model_types = set()
    for table in names.MODEL_TASK_MAPPING_NAMES.values():
        model_types |= set(table)
    missing = sorted(
        model_types - set(names.CONFIG_MAPPING_NAMES) - _CONFIG_COVERAGE_EXEMPT
    )
    assert not missing, (
        "model_type(s) resolvable via a model table but absent from CONFIG_MAPPING_NAMES "
        "(AutoZMConfig raises where AutoZM* succeeds); add the config alias, or an "
        f"exemption with a reason for a genuinely config-less model: {missing}"
    )


def test_read_model_type_rejects_bare_variant():
    with pytest.raises(ValueError, match="repo id"):
        A.read_model_type("resnet50_a1_in1k")


def test_register_override():
    class _Dummy:
        pass

    zm.AutoZModel.register("zzz_fake_type", _Dummy)
    try:
        assert zm.AutoZModel.mapping()["zzz_fake_type"] is _Dummy
    finally:
        A._MODEL_OVERRIDES.get("Model", {}).pop("zzz_fake_type", None)


# ---- table integrity (validity + completeness vs the code) ----


def test_every_table_value_resolves_and_matches_its_task():
    """No dangling / mis-filed entries: each value is a real class ending in its task."""
    for task, table in names.MODEL_TASK_MAPPING_NAMES.items():
        for model_type, class_name in table.items():
            A._resolve_class(class_name)  # raises if the class was renamed/removed
            if class_name in _MULTI_TASK_CLASSES:
                assert task in _MULTI_TASK_CLASSES[class_name], (class_name, task)
                continue
            assert _task_of(class_name) == task, (
                f"{class_name} is in the {task!r} table but its task is "
                f"{_task_of(class_name)!r}"
            )
    for flat in (
        names.CONFIG_MAPPING_NAMES,
        names.TOKENIZER_MAPPING_NAMES,
        names.PROCESSOR_MAPPING_NAMES,
        names.IMAGE_PROCESSOR_MAPPING_NAMES,
    ):
        for class_name in flat.values():
            A._resolve_class(class_name)


_COVERAGE_EXEMPT = {
    # Collision losers: a family sharing one config model_type where ONE committed class
    # loads either checkpoint -- the table holds it, the other is loadable via its own class.
    # (Llama2Model now has its own "llama2" MODEL row; only its TextGenerate head stays a loser.)
    "Llama2TextGenerate",
    "DepthAnythingV1Model",
    "DepthAnythingV1DepthEstimation",
    # Genuinely-ambiguous multimodal siblings: their shared HF model_type ("gemma4",
    # "qwen3_5") is AMBIGUOUS-only and RAISES (a text checkpoint can't load into the vision
    # tower and vice versa), so neither is a table default; load them via the concrete class.
    "Gemma4MultimodalModel",
    "Qwen3_5VLModel",
    # Components of a Stable Diffusion ZMDiffusion (loaded through it), never hosted
    # repos of their own; keep diffusers' names, which carry no task suffix.
    "AutoencoderKL",
    "SD3Transformer2DModel",
}


def _has_model_type(cls):
    if _hf_types(cls):
        return True
    config_cls = getattr(cls, "config_class", None)
    return bool(config_cls is not None and getattr(config_cls, "model_type", None))


def test_every_autodetectable_model_class_appears_in_a_table():
    """Every model class that carries a model_type is reachable through some AutoZM table
    (catches a new model added to the code but not to the hand-maintained tables). Bare
    backbones with no model_type are skipped: a repo has nothing to autodetect on, and they
    load via a task sibling or the concrete class. Explicit component-only classes
    are covered by their Auto-loadable pipeline owner rather than a task row."""
    mapped = set()
    for table in names.MODEL_TASK_MAPPING_NAMES.values():
        mapped.update(table.values())
    missing = sorted(
        name
        for name, cls in _iter_model_classes()
        if _has_model_type(cls)
        and name not in mapped
        and name not in _COVERAGE_EXEMPT
        and name not in names.COMPONENT_ONLY_MODEL_NAMES
    )
    assert not missing, (
        "model class(es) with a model_type absent from "
        "zeromodels/auto/auto_mapping_names.py; add a row to the matching task table: "
        f"{missing}"
    )


def test_component_only_contract_has_real_unmapped_components_and_mapped_owners():
    """Keep the explicit exclusions narrow: no stale names or hidden task rows."""
    exported = dict(_iter_model_classes())
    mapped = {
        name
        for table in names.MODEL_TASK_MAPPING_NAMES.values()
        for name in table.values()
    }
    for component, owner in names.COMPONENT_ONLY_MODEL_NAMES.items():
        assert component in exported, f"Stale component-only entry: {component}"
        assert _has_model_type(exported[component]), component
        assert component not in mapped, f"Remove obsolete exclusion: {component}"
        assert component not in _COVERAGE_EXEMPT, component
        assert owner in exported and owner in mapped, owner
        assert component != owner


def test_diffusers_public_api_is_the_pipeline_and_the_tokenizer():
    import zeromodels.diffusers as diffusers

    assert diffusers.__all__ == ["ZMDiffusion", "ZMDiffusionTokenizer"]


@pytest.mark.parametrize(
    "model_type",
    [
        "stable_diffusion",
        "stable_diffusion_2",
        "stable_diffusion_xl",
        "stable_diffusion_xl_refiner",
        "stable_diffusion_3",
        "stable_diffusion_3_5",
        "qwen_image",
        "qwen_image_21",
    ],
)
def test_diffusion_auto_routes_resolve_to_zm_diffusion(model_type):
    """Every diffusion family loads through the one pipeline class and tokenizer:
    the backbone and task autos name ZMDiffusion, the tokenizer auto names
    ZMDiffusionTokenizer, and ZMDiffusion knows the model_type."""
    from zeromodels.diffusers.diffusion_model import DIFFUSION_FAMILIES

    task = "ImageToImage" if model_type.endswith("_refiner") else "TextToImage"
    assert names.MODEL_TASK_MAPPING_NAMES["Model"][model_type] == "ZMDiffusion"
    assert names.MODEL_TASK_MAPPING_NAMES[task][model_type] == "ZMDiffusion"
    assert names.TOKENIZER_MAPPING_NAMES[model_type] == "ZMDiffusionTokenizer"
    assert model_type in DIFFUSION_FAMILIES
    assert "ZMDiffusion" not in names.COMPONENT_ONLY_MODEL_NAMES


# Classes whose zm config model_type DELIBERATELY differs from the HF checkpoint's
# model_type (not the "rejects its own repo" bug): HF DeBERTa-v3 checkpoints carry the
# "deberta-v2" config type; the MiT backbone is HF's SegFormer encoder ("segformer"); the
# Gemma 4 unified text head loads the "gemma4_unified" repo; Llama 2 checkpoints carry HF
# model_type "llama"; GLM-5 MoE checkpoints carry HF "glm_moe_dsa".
_HF_TYPE_CROSSNAME_EXEMPT = {
    "DebertaV3Model",
    "DebertaV3MaskedLM",
    "DebertaV3SequenceClassify",
    "DebertaV3TokenClassify",
    "DebertaV3QnA",
    "DebertaV3MultipleChoice",
    "MiTModel",
    "MiTImageClassify",
    "Gemma4UnifiedTextGenerate",
    "Llama2Model",
    "Llama2TextGenerate",
    "Glm5MoeModel",
    "Glm5MoeTextGenerate",
}


def _hf_type_variants(model_type):
    # a config model_type, normalized (HF uses hyphens, zm uses underscores) plus its base
    # after dropping a head suffix (a "<base>_text" head loads the "<base>" HF repo).
    yield model_type.replace("-", "_")
    for suffix in ("_text", "_vision"):
        if model_type.endswith(suffix):
            yield model_type[: -len(suffix)].replace("-", "_")


def test_class_accepts_its_own_config_model_type():
    """A class's HF_MODEL_TYPE must accept its own config_class.model_type (up to
    hyphen/underscore and a head suffix), so `from_weights("hf:...")` on the very repo the
    docstring names is not rejected by assert_hf_model_type. SigLIP2 shipped
    HF_MODEL_TYPE "siglip" while its config is "siglip2", so it rejected every siglip2
    checkpoint (AUTO-3)."""
    bad = []
    for name, cls in _iter_model_classes():
        if name in _HF_TYPE_CROSSNAME_EXEMPT:
            continue
        hf = getattr(cls, "HF_MODEL_TYPE", None)
        config_cls = getattr(cls, "config_class", None)
        model_type = getattr(config_cls, "model_type", None) if config_cls else None
        if hf is None or model_type is None:
            continue
        accepted = {h.replace("-", "_") for h in ((hf,) if isinstance(hf, str) else hf)}
        if not (set(_hf_type_variants(model_type)) & accepted):
            bad.append(
                f"{name}: config model_type {model_type!r} not in HF_MODEL_TYPE {hf!r}"
            )
    assert not bad, (
        "class(es) whose HF_MODEL_TYPE rejects their own config_class.model_type -- "
        "from_weights('hf:...') on their own checkpoint fails assert_hf_model_type; fix "
        f"HF_MODEL_TYPE (or add a documented cross-name exemption): {bad}"
    )


# model_types that INTENTIONALLY resolve across two directories; the exact family set
# is pinned so a genuine mix-up is still caught.
_CROSS_FAMILY_EXEMPT = {
    # HF's "segformer" model_type covers SegFormer (segmentation) AND its MiT encoder
    # used as a classifier; zeromodels splits them across dirs but shares the type (see
    # the AMBIGUOUS_HF_TYPES comment). zeromodels repos use distinct "mit"/"segformer".
    "segformer": {"mit", "segformer"},
    # Qwen2.5-VL reuses Qwen2-VL's processor: Qwen2_5VLProcessor IS Qwen2VLProcessor,
    # defined in the qwen2_vl module. The model / config are qwen2_5_vl.
    "qwen2_5_vl": {"qwen2_5_vl", "qwen2_vl"},
    "qwen2_5_vl_text": {"qwen2_5_vl", "qwen2_vl"},
    # EmbeddingGemma 2 sees images through Gemma 4's vision tower and its
    # preprocessing: the checkpoint's image processor IS Gemma4ImageProcessor.
    "embedding_gemma2": {"embedding_gemma2", "gemma4"},
}


def test_no_cross_family_model_type():
    """Every table (model tasks + config/tokenizer/processor/image-processor) must
    resolve a given model_type to classes from ONE family directory, so the Auto*
    loaders hand back a coherent (model, config, processor) triple. ZOO-2: `gemma4_text`
    text-generation resolved to the gemma4_unified class while every other gemma4_text
    row stayed in gemma4, and depth_anything's config/image-processor lagged its V2
    model. The genuinely-shared model_types are allowlisted with their exact family set."""

    def family(class_name):
        parts = A._resolve_class(class_name).__module__.split(".")
        # Model-zoo families are nested; standalone APIs are a top-level package.
        return parts[2] if parts[1] == "models" else parts[1]

    per_type = {}
    for task, table in names.MODEL_TASK_MAPPING_NAMES.items():
        for model_type, class_name in table.items():
            per_type.setdefault(model_type, {})[f"model:{task}"] = family(class_name)
    for table_name, table in [
        ("config", names.CONFIG_MAPPING_NAMES),
        ("tokenizer", names.TOKENIZER_MAPPING_NAMES),
        ("processor", names.PROCESSOR_MAPPING_NAMES),
        ("image_processor", names.IMAGE_PROCESSOR_MAPPING_NAMES),
    ]:
        for model_type, class_name in table.items():
            per_type.setdefault(model_type, {})[table_name] = family(class_name)

    bad = []
    for model_type, by_table in sorted(per_type.items()):
        fams = set(by_table.values())
        if len(fams) > 1 and _CROSS_FAMILY_EXEMPT.get(model_type) != fams:
            bad.append(f"{model_type!r}: {by_table}")
    assert not bad, (
        "model_type(s) whose tables resolve to different families -- the Auto* loaders "
        "would return a mismatched (model, config, processor) triple; fix the mapping "
        f"(or allowlist a genuinely-shared type with its exact family set): {bad}"
    )


# Families intentionally covered by a shared or differently named documentation page.
# Keep this mapping explicit: any new package must get its own docs page or be added here
# with the page that documents it.
_SHARED_MODEL_DOCS = {
    "classification_backbones.md": {
        "cait",
        "convmixer",
        "convnext",
        "convnextv2",
        "deit",
        "densenet",
        "efficientformer",
        "efficientnet",
        "efficientnet_lite",
        "efficientnetv2",
        "flexivit",
        "inception_next",
        "inception_resnetv2",
        "inceptionv3",
        "inceptionv4",
        "levit",
        "maxvit",
        "mit",
        "mlp_mixer",
        "mobilenetv2",
        "mobilenetv3",
        "mobilenetv4",
        "nextvit",
        "pit",
        "poolformer",
        "regnet",
        "res2net",
        "resmlp",
        "resnet",
        "resnetv2",
        "resnext",
        "senet",
        "swin",
        "swinv2",
        "vgg",
        "vit",
        "xception",
    },
    "deberta.md": {"deberta_v2", "deberta_v3"},
    "dinov2.md": {"dino_v2"},
    "dinov3.md": {"dino_v3"},
}


def test_every_model_family_is_documented():
    """Every model package has its own page or an explicit shared-page entry."""
    root = Path(__file__).resolve().parents[2]
    docs_dir = root / "docs"
    model_dirs = {
        path.name
        for path in (root / "zeromodels" / "models").iterdir()
        if path.is_dir() and not path.name.startswith("_")
    }
    own_pages = {path.stem for path in docs_dir.glob("*.md")}

    shared_families = set()
    for page, families in _SHARED_MODEL_DOCS.items():
        assert (docs_dir / page).is_file(), (
            f"shared model docs page does not exist: {page}"
        )
        overlap = shared_families & families
        assert not overlap, (
            f"model families listed under multiple shared pages: {overlap}"
        )
        shared_families.update(families)

    stale = sorted(shared_families - model_dirs)
    assert not stale, f"shared model docs entries without a model package: {stale}"

    missing = sorted(model_dirs - own_pages - shared_families)
    assert not missing, (
        "model family package(s) without documentation; add docs/<family>.md or an "
        f"explicit _SHARED_MODEL_DOCS entry: {missing}"
    )
