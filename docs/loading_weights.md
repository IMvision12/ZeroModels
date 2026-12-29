---
hide:
  - navigation
---

# Loading Weights

Every model and preprocessor loads through one call:

```python
model = SegFormerSemanticSegment.from_weights("zeromodels/segformer_b0_ade_512")
```

There are **two ways** to write that id, and the prefix picks between them:

| # | Way | What happens | Use it for |
|---|---|---|---|
| 1 | [**`zeromodels/<name>`**](#1-hub-keras-weights) | The repo's `zm_config.json` rebuilds the model and `model.weights.h5` (or a sharded `.weights.json`) loads with no conversion. | Every checkpoint we host: vision, detection, segmentation, depth, speech, text encoders, CLIP-family, classification backbones, diffusion, and most LLMs and VLMs |
| 2 | [**`hf:<org>/<repo>`**](#2-the-hf-prefix) | The original safetensors are downloaded, and converted while they are read. | Everything else: the checkpoints too large for us to host (Llama, Mistral, DeepSeek, Kimi, ...), fine-tunes, community weights, and `timm` repos |

```python
model = SegFormerSemanticSegment.from_weights(
    "zeromodels/segformer_b0_ade_512"
)  # 1: Keras weights
model = LlamaTextGenerate.from_weights("hf:meta-llama/Llama-3.2-1B")  # 2: converted
```

Tokenizers and processors take the same two forms. A name with no `/`, such as
`"llama3-8b"`, is not a repo and raises an error that shows both.

## 1. Hub Keras weights

Official checkpoints live under the [zeromodels](https://huggingface.co/zeromodels) org on
Hugging Face. Each repo is self-describing:

- `zm_config.json` — model class + flat architecture fields
- `model.weights.h5` (or sharded `model.weights.json` + shard files)
- optionally `zm_preprocessor.json` — processor / tokenizer settings

```python
model = SegFormerSemanticSegment.from_weights("zeromodels/segformer_b0_ade_512")
processor = SegFormerImageProcessor.from_weights("zeromodels/segformer_b0_ade_512")
```

Nothing is converted at load time: the weight file is downloaded once (with a tqdm
progress bar), cached, and handed to Keras's own `load_weights`. That makes this the
simplest path, so use it wherever the checkpoint is hosted. Your own repo works the same way
(`from_weights("<user>/my-model")`) when it carries a `zm_config.json`.

Sharded Hub repos work the same way: a `.weights.json` index pulls every shard it lists
from the same repo before loading.

## 2. The `hf:` prefix

Put `hf:` in front of any Hub repo. It is fetched, converted, and loaded in the same call.
There is no offline conversion step and no intermediate file to manage.

```python
model = Qwen2TextGenerate.from_weights("hf:Qwen/Qwen2-1.5B-Instruct")
tokenizer = Qwen2Tokenizer.from_weights("hf:Qwen/Qwen2-1.5B-Instruct")
```

The models that load only this way are the largest ones. A Keras copy of a checkpoint with
hundreds of GB would duplicate weights the upstream Hub already serves, so their pages list
`hf:` ids and carry a red banner saying so.

This is the work of **zeroload**, the loading engine of ZeroModels. Converting on every
load is cheap with it, because no weight is held twice. Each one goes from the file to its
place in the model in pieces of a few MB, and is transposed, split or cast on the way. The
download stays in the Hugging Face cache, so the next load only reads the disk. See
[How conversion works](#how-conversion-works).

On a CPU, later loads are faster still, because the model uses its weights from the disk.
Each backend does this in its own way, without any argument:

| Backend | What the model uses | Extra disk space |
|---|---|---|
| PyTorch | [The checkpoint itself](#weights-that-stay-in-their-file), when `load_dtype` is its dtype | None |
| JAX, TensorFlow | A [ready file](#ready-files), which the first load makes | As much as the weights of the model |

On a GPU, every load copies the weights there, on all three backends. That needs a few GB
of RAM, not as much as the model is large. See [Loading to a GPU](#loading-to-a-gpu).

If the checkpoint is too big for your disk, stream it. The weights then go from the Hub
straight into the model and nothing is written to disk:

```python
model = Qwen3TextGenerate.from_weights("hf:Qwen/Qwen3-4B", stream=True)
```

This also happens on its own, with a message, when a sharded checkpoint does not fit in
the free disk space. `stream=False` turns that off.

Some families are **gated**. Accept the license on the upstream Hub repo and authenticate:

```shell
huggingface-cli login          # or: export HF_TOKEN=...
```

What that does:

1. Downloads `config.json` and checks its `model_type` against the class.
2. Maps that config into constructor arguments (`config_from_hf`) and builds the model.
3. Downloads the safetensors and reads each one straight into the Keras variables, to the
   place the model's converter (`transfer_from_hf`) gives it: transposed, split, and fused
   as each architecture requires.

This needs neither `transformers` nor `torch`, so the conversion happens wherever you are
running, on any backend. The exception is an old repo that has only `pytorch_model.bin`
files: `torch` has to read those, and holds them in memory while it does.

Because step 2 reads the repo's own config, a fine-tune with a different class count,
vocabulary, or image size needs no extra arguments: it is read off the checkpoint. That is
what makes community weights work.

```python
model = SegFormerSemanticSegment.from_weights("hf:<user>/segformer-my-dataset")
```

Point a class at the wrong checkpoint and it fails immediately rather than deep inside the
transfer:

```python
SegFormerSemanticSegment.from_weights("hf:openai/clip-vit-base-patch16")
```

```
ValueError: SegFormerSemanticSegment can only load HF models whose config.json model_type
is segformer, but 'openai/clip-vit-base-patch16' has model_type='clip'. This zeromodels
class is the wrong destination for that checkpoint.
```

Classification backbones can also convert from **timm-style** repos, which carry no
`model_type`. There the variant is inferred from the repo name, and `variant=` overrides it
when a fine-tune does not follow the timm naming convention:

```python
model = ResNetImageClassify.from_weights("hf:timm/resnet50.a1_in1k")
model = ResNetImageClassify.from_weights("hf:<user>/my-resnet", variant="resnet50")
```

The classification weights we host load as Keras weights:

```python
model = ResNetImageClassify.from_weights("zeromodels/resnet50_a1_in1k")
```

> **Load the processor from the same source as the model.** A fine-tune can ship a
> different tokenizer, label set, or normalization; mismatching them fails quietly with
> wrong output rather than loudly with an error.

## Variants and Hub repo ids

Each model page has a table of its checkpoints. Where it lists variant names, load them as
`zeromodels/<variant>`:

```python
model = SegFormerSemanticSegment.from_weights("zeromodels/segformer_b0_ade_512")
```

Where it lists `hf:` ids, use them as they are.

The architecture travels with the checkpoint (`zm_config.json` on Hub Keras repos, or the
upstream `config.json` for `hf:` ids), so you do not pass `hidden_size`,
`num_layers`, or `num_classes` unless you are overriding them on purpose.

## Caching

Downloads are cached, so the second load of the same weights is local:

- Hub Keras `.h5` / `.json` files land in `~/.downloads` (streamed with tqdm).
- Hub metadata and safetensors use the standard `huggingface_hub` cache, shared with
  anything else on the machine that has pulled the same repo. `HF_HOME` moves it. On an
  ephemeral machine (Colab, CI), point it at persistent storage.

On JAX and TensorFlow, a load on the CPU also keeps a converted copy, the
[ready file](#ready-files). On PyTorch and on a GPU there is no second copy. With
`stream=True` nothing is cached at all, so every load downloads the weights again.

> Older versions could keep a converted copy with `cache_converted=True`. The argument
> still works but does nothing except warn. You can delete the folder it filled,
> `~/.cache/zeromodels/converted`.

## How conversion works

The `hf:` way uses zeroload, which is in `zeromodels.conversion.zeroload`. You never have
to call it yourself. It works in two steps:

1. **Record.** The model is built with variables that have a shape but no memory, and of
   layers that are alike only the first one is traced. The model's converter then runs
   once, on arrays that have a shape but no data. That records where every byte of the
   checkpoint belongs. Only the headers of the files are read.
2. **Fill.** Many threads read the bytes, from disk or from the Hub, and write them to
   that place. Transposing, splitting, joining and casting happen on small pieces.

So a load needs memory for the model itself and up to about 2 GB for the pieces in
flight, however large the checkpoint is.

### Loading to a GPU

Every weight is put together in RAM and then copied to the GPU. The RAM of a weight that has
arrived is used for the next one, so the system does not have to prepare new memory for
each. This happens for every `hf:` model, without any argument:

| Backend | RAM for weights on their way |
|---|---|
| TensorFlow, and PyTorch below 20 GB of weights | Up to about 2 GB |
| JAX, which copies in the background | Up to about 3 GB |
| PyTorch with CUDA, from 20 GB of weights | Up to about 4 GB, *pinned* |

A GPU copies from pinned RAM about three times as fast. It takes time to set up, so smaller
models do without, and so does a system that does not allow it. A single weight that is
larger than these numbers needs RAM for its full size.

### Weights that stay in their file

On PyTorch with a CPU model, a weight that the downloaded file already holds in the model's
dtype is not copied at all, transposed or not. The model uses the file itself, as
Transformers does: the system reads a part when it is first used, and may drop it again when
memory is short. So such a load takes little time and memory, and the first run of the model
does the reading. Keep in mind that:

- The checkpoint must be in the dtype you load. Most models load as `float32` unless you
  say otherwise, while most `hf:` checkpoints are stored in `bfloat16`, so pass
  `load_dtype="bfloat16"` for those. Weights that are cast, joined or computed are copied.
- Training and `assign` work as usual. Changes stay in memory and never reach the file.
- The file has to stay as it is while the model is in use. Windows does not let you delete
  it until then.

JAX and TensorFlow cannot do this with the checkpoint. Its weights are turned compared to
Keras, and lie at addresses that TensorFlow does not accept.

### Ready files

On JAX and TensorFlow, a load on the CPU writes the converted model to a file and uses the
weights from there, in the same way as PyTorch uses the checkpoint. The first load takes
longer, because it makes the file, and says where the file is. After that a load only
builds the model. The weights are read during the first run, so that run is slower for a
large model.

This happens on its own for models of 100 MB and more, if the file takes at most half of
the free disk space and the weights are not streamed. `ready_file` overrides that:

```python
model = Qwen3TextGenerate.from_weights("hf:Qwen/Qwen3-4B", ready_file=False)
```

| `ready_file` | Effect |
|---|---|
| `None` (default) | Make and use the file where it helps |
| `False` | Never. Good for a model that you load only once |
| `True` | Always, also for a small, streamed or GPU model. Raises an error if there is no room |

- The file takes as much disk space as the weights of the model, next to the download. With
  `stream=True, ready_file=True` there is no download to keep, but each load then needs
  the Hub for the headers of the checkpoint.
- Ready files are in `$HF_HOME/zeromodels`, by default `~/.cache/huggingface/zeromodels`.
  You can delete them while no model uses them. The next load makes a new one.
- JAX and TensorFlow share the file. Another `load_dtype`, another commit of the checkpoint
  or a changed converter gets a file of its own, and the old one stays until you delete it.
- Any `load_dtype` works, also one that is not the dtype of the checkpoint.
- Changes to the model never reach the file.
- There is no such file on PyTorch, for `zeromodels/<name>` ids and for
  `pytorch_model.bin` checkpoints. `ready_file=True` gives a warning there.

**The first run on JAX** also has to compile the model. JAX can keep the result on disk for
the next process. Set this before you start Python:

```shell
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

The second line is needed because JAX otherwise keeps only what took more than a second to
compile, and most operations of a model take less.

### Weight maps

The record of a conversion can be saved as a small `.zmap` file. It holds the exact
commit of the checkpoint and no weights. You can make one on a laptop for a model that
only fits on a server:

```python
from zeromodels.conversion import zeroload
from zeromodels.models.qwen3_moe import Qwen3MoeTextGenerate

plan = zeroload.compile(Qwen3MoeTextGenerate, "Qwen/Qwen3-235B-A22B")
plan.save("qwen3-235b.zmap")

model = zeroload.load(Qwen3MoeTextGenerate, "qwen3-235b.zmap")
```

`zeroload.load` also takes a repo id or a local folder instead of a map. From the Hub it
always streams. The command line shows what is in a checkpoint, and makes maps:

```shell
python -m zeromodels.conversion.zeroload show Qwen/Qwen3-4B
python -m zeromodels.conversion.zeroload plan zeromodels.models.qwen3:Qwen3TextGenerate Qwen/Qwen3-4B
```

### Writing a converter

`transfer_from_hf(model, state_dict)` stays ordinary code that looks up arrays and assigns
them. Indexing, `reshape`, `transpose`, `split`, `concatenate`, `stack` and `astype` are
recorded. Anything that computes new values, such as a sum, also works, but its inputs are
then read in full on the spot. A model that creates its weights only when it is called
needs a `build_for_transfer` method that creates them.

## Loading big checkpoints

Three independent flags, composable, for checkpoints that do not comfortably fit:

| Flag | Trades against | Effect |
|---|---|---|
| `load_dtype="bfloat16"` | Device memory | Builds under a bf16 policy so a bf16 checkpoint stays ~2 bytes/param instead of being upcast to fp32. |
| `stream=True` | Disk space | Loads from the Hub straight into the model, with no copy on disk. The next load downloads again. |
| `quantization="int8"` | Device memory | Weight-only quantization of Dense and Embedding layers, roughly 4x, or 8x for `"int4"`. The model builds at `load_dtype` and quantizes after, so peak memory during the load is the float model. See [Quantization](quantization.md). |

```python
model = Qwen3TextGenerate.from_weights(
    "hf:Qwen/Qwen3-8B",
    load_dtype="bfloat16",
    quantization="int8",
)
```

These are memory optimizations, not speed ones. Weight-only quantization in particular
dequantizes on the fly, so it buys footprint, not throughput.

## Architecture only, and partial loads

`load_weights=False` builds the architecture with random initialization. For an `hf:` id
or a Hub Keras repo the config is still fetched to size the model, but the weight files are
not downloaded.

```python
model = SegFormerSemanticSegment.from_weights(
    "zeromodels/segformer_b0_ade_512", load_weights=False
)
```

`skip_mismatch=True` loads everything whose shape agrees and leaves the rest at its
initializer, which is how you keep a pretrained backbone while swapping the head:

```python
model = SegFormerSemanticSegment.from_weights(
    "zeromodels/segformer_b0_ade_512", num_classes=7, skip_mismatch=True
)
print(model.output_shape)
```

```
List of objects that could not be loaded:
[<Conv2D name=head_classifier, built=True>]
(None, 512, 512, 7)
```

Either way it tells you what it skipped. The Hub Keras `.h5` path reports it as the Keras
warning above; the converter path (`hf:` ids) prints its own
line instead:

```
[from_weights] skip_mismatch: left 2 weight(s) at their initialized values due to
shape mismatch (e.g. a resized head): [...]
```

Read that list. It is your only signal that the head really was the only thing left
untrained.

## Being explicit

`from_weights` dispatches to two classmethods you can also call directly, when you would
rather the source be visible at the call site than encoded in the identifier:

```python
model = SegFormerSemanticSegment.from_hub_repo("zeromodels/segformer_b0_ade_512")
model = SegFormerSemanticSegment.from_hf("nvidia/segformer-b0-finetuned-ade-512-512")
```

Full signatures are in [Main Classes](main_classes.md#loading-weights).
