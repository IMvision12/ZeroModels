"""Load a checkpoint of another library into a Keras model without holding it in memory.

A converter is ordinary code: it takes ``{name: array}``, transposes, splits and joins
arrays, and assigns them to variables. Run on real arrays it needs every weight in RAM,
twice for some. Here it runs once on arrays that have a shape but no data
(:class:`TracedArray`), which records where each byte of the checkpoint belongs. Then the
bytes are read straight to that place, in small tiles and from many threads.

``from_weights("hf:...")`` does this for every model with a converter. The steps are
usable on their own too:

    from zeromodels.conversion import zeroload

    plan = zeroload.compile(Qwen3MoeTextGenerate, "Qwen/Qwen3-235B-A22B")
    plan.save("qwen3-235b.zmap")  # a few MB: where the bytes go, not the bytes
    model = zeroload.load(Qwen3MoeTextGenerate, "qwen3-235b.zmap")

======================  ==============================================================
``sources``             checkpoints on disk, on the Hub or on any HTTPS server
``trace``               arrays without data that record moves
``codecs``              weights stored in 8 bits or fewer with a table of scales
``plan``                the recorded map, and its ``.zmap`` file
``engine``, ``kernels``  read, decode, transpose and place the bytes
``skeleton``            Keras models whose variables have no memory yet
``repeat``              trace a layer once when a model has many like it
``keras_weights``       run a converter on a skeleton, and fill it
``staging``             RAM for weights on their way to a GPU, used again and again
``ready``               a converted model on disk, for JAX and TensorFlow
``loader``              the three steps together, for ZeroModels classes
======================  ==============================================================
"""

from zeromodels.conversion.zeroload.engine import ArraySink, Stats
from zeromodels.conversion.zeroload.loader import build_and_load, compile, load
from zeromodels.conversion.zeroload.plan import Plan
from zeromodels.conversion.zeroload.sources import (
    Checkpoint,
    SourceChanged,
    SourceError,
    SourceFile,
)
from zeromodels.conversion.zeroload.trace import TracedArray, tracing
