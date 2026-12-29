"""Load real checkpoints with ``from_weights`` and compare them with their source.

    python tests/colab/real_models.py          # every case, each in its own process
    python tests/colab/real_models.py qwen2    # the cases whose name contains "qwen2"

Downloads several GB: meant for Colab (see heavy_tests.ipynb), not for CI.
"""

import json
import os
import subprocess
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

TEXT = "The capital of France is"
# name -> (kind, class, hf repo, zeromodels repo or None, from_weights arguments)
CASES = {
    "qwen2-0.5b": (
        "text",
        "qwen2.Qwen2TextGenerate",
        "Qwen/Qwen2-0.5B-Instruct",
        "qwen2-0.5b-instruct",
        {"load_dtype": "float32"},
    ),
    "qwen2-0.5b-stream": (
        "text",
        "qwen2.Qwen2TextGenerate",
        "Qwen/Qwen2-0.5B-Instruct",
        None,
        {"load_dtype": "float32", "stream": True},
    ),
    "llama-smollm2-135m": (
        "text",
        "llama.LlamaTextGenerate",
        "HuggingFaceTB/SmolLM2-135M",
        None,
        {"load_dtype": "float32"},
    ),
    "qwen3-0.6b": (
        "text",
        "qwen3.Qwen3TextGenerate",
        "Qwen/Qwen3-0.6B",
        None,
        {"load_dtype": "float32"},
    ),
    "gemma3-270m-hosted": (
        "hosted",
        "gemma3.Gemma3TextGenerate",
        None,
        "gemma-3-270m",
        {},
    ),
    "qwen3-4b-bf16": (
        "text",
        "qwen3.Qwen3TextGenerate",
        "Qwen/Qwen3-4B",
        None,
        {"load_dtype": "bfloat16"},
    ),
    "resnet50-timm": (
        "image",
        "resnet.ResNetImageClassify",
        "timm/resnet50.a1_in1k",
        "resnet50_a1_in1k",
        {},
    ),
    "segformer-b0": (
        "image",
        "segformer.SegFormerSemanticSegment",
        "nvidia/segformer-b0-finetuned-ade-512-512",
        "segformer_b0_ade_512",
        {},
    ),
    "clip-b16": (
        "weights",
        "clip.CLIPModel",
        "openai/clip-vit-base-patch16",
        "clip_vit_base_16",
        {},
    ),
    "minilm-sentence": (
        "sentence",
        None,
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
        {},
    ),
}


def peak_gb():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def model_class(path):
    import importlib

    family, name = path.split(".")
    return getattr(importlib.import_module(f"zeromodels.models.{family}"), name)


def reference_logits(repo, dtype):
    """Logits of the original model, in a process of its own to keep memory apart."""
    code = f"""
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained({repo!r})
ids = tok({TEXT!r}, return_tensors="pt").input_ids
model = AutoModelForCausalLM.from_pretrained({repo!r}, dtype=torch.{dtype})
with torch.no_grad(): logits = model(ids).logits.float().numpy()
np.savez("/tmp/reference.npz", ids=ids.numpy(), logits=logits)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    import numpy as np

    return np.load("/tmp/reference.npz")


def same_weights(a, b):
    """The largest difference between two models' weights."""
    import numpy as np
    from keras import ops

    assert len(a.weights) == len(b.weights), (len(a.weights), len(b.weights))
    worst = 0.0
    for x, y in zip(a.weights, b.weights):
        x, y = (ops.convert_to_numpy(ops.cast(v, "float32")) for v in (x, y))
        assert x.shape == y.shape, (x.shape, y.shape)
        if x.size:
            worst = max(worst, float(np.abs(x - y).max()))
    return worst


def run_case(name):
    import numpy as np
    from huggingface_hub import snapshot_download
    from keras import ops

    kind, path, hf, hosted, kwargs = CASES[name]
    out = {}
    if hf and not kwargs.get("stream"):
        patterns = ["*.json", "*.safetensors", "*.txt", "*.model"]
        start = time.time()
        snapshot_download(hf, allow_patterns=patterns)
        out["download_s"] = round(time.time() - start, 1)

    if kind == "sentence":
        from zeromodels.sentence_transformers import (
            ZMSentenceTransformer,
            ZMSentenceTransformerTokenizer,
        )

        texts = ["A cat on a mat.", "A dog on a mat."]
        rows = []
        for source in (f"hf:{hf}", f"zeromodels/{hosted}"):
            model = ZMSentenceTransformer.from_weights(source)
            tokenizer = ZMSentenceTransformerTokenizer.from_weights(source)
            rows.append(np.asarray(model.encode(texts, tokenizer=tokenizer)))
        out["hf_vs_hosted"] = float(np.abs(rows[0] - rows[1]).max())
        out["ok"] = out["hf_vs_hosted"] < 1e-4
        return out

    cls = model_class(path)
    source = f"hf:{hf}" if hf else f"zeromodels/{hosted}"
    start = time.time()
    model = cls.from_weights(source, **kwargs)
    out["load_s"] = round(time.time() - start, 1)
    out["model_gb"] = round(sum(w.value.nbytes for w in model.weights) / 1e9, 2)
    out["peak_gb"] = round(peak_gb(), 2)
    out["ok"] = True

    if kind == "text":
        dtype = kwargs["load_dtype"]
        reference = reference_logits(hf, dtype)
        ids = reference["ids"].astype("int32")
        got = model({"input_ids": ids, "attention_mask": np.ones_like(ids)})
        got = got["logits"] if isinstance(got, dict) else got
        got = ops.convert_to_numpy(ops.cast(got, "float32"))
        expected = reference["logits"][..., : got.shape[-1]]
        out["max_logit_diff"] = float(np.abs(got - expected).max())
        # How much less the reference likes our choice of the next token than its own.
        ours = np.take_along_axis(expected, got.argmax(-1)[..., None], -1)[..., 0]
        out["next_token_gap"] = float((expected.max(-1) - ours).max())
        # bfloat16 keeps 8 bits: Transformers itself is up to 2.9 away from its own
        # float32 logits on Qwen2-0.5B, so there only the choice of tokens is checked.
        out["ok"] = out["next_token_gap"] < 0.5 and (
            dtype != "float32" or out["max_logit_diff"] < 1e-2
        )
    if kind != "hosted" and hosted:
        other = cls.from_weights(f"zeromodels/{hosted}", load_dtype="float32")
        out["hf_vs_hosted"] = same_weights(model, other)
        # A hosted copy may be stored in bf16, which rounds to 8 bits.
        out["ok"] = out["ok"] and out["hf_vs_hosted"] < 2e-1
    return out


def main(wanted=""):
    names = [n for n in CASES if wanted in n]
    failed = []
    for name in names:
        start = time.time()
        done = subprocess.run(
            [sys.executable, __file__, "--case", name], capture_output=True, text=True
        )
        lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
        result = json.loads(lines[-1][7:]) if lines else {"ok": False}
        ok = done.returncode == 0 and result.pop("ok", False)
        print(
            f"{'PASS' if ok else 'FAIL'} {name} ({time.time() - start:.0f}s) {result}"
        )
        if not ok:
            failed.append(name)
            print(done.stdout[-1500:], done.stderr[-3000:], sep="\n")
        sys.stdout.flush()
    print(f"{len(names) - len(failed)} of {len(names)} real models passed")
    return bool(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:
        print("RESULT " + json.dumps(run_case(sys.argv[2])))
    else:
        sys.exit(main(*sys.argv[1:2]))
