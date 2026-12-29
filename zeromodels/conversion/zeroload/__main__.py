"""Look at checkpoints and weight maps, and make weight maps for ZeroModels classes.

python -m zeromodels.conversion.zeroload show Qwen/Qwen3-4B
"""

import argparse
import importlib
import os
import sys
from collections import Counter

from zeromodels.conversion.zeroload.plan import Plan
from zeromodels.conversion.zeroload.sources import Checkpoint, SourceError


def main(argv=None):
    prog = "python -m zeromodels.conversion.zeroload"
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser(
        "show", help="describe a checkpoint (from its headers alone) or a .zmap plan"
    )
    show.add_argument("source", help="org/repo, a URL, a local path or a .zmap file")
    show.add_argument("--names", action="store_true", help="list every tensor")

    plan = commands.add_parser("plan", help="make a .zmap plan for a ZeroModels class")
    plan.add_argument(
        "model", help="module:Class, e.g. zeromodels.models.qwen3:Qwen3TextGenerate"
    )
    plan.add_argument("source", help="org/repo or a local folder")
    plan.add_argument("-o", "--output", help="default: <repo name>.zmap")
    plan.add_argument("--dtype", help="dtype of the model (default: the checkpoint's)")
    plan.add_argument("--revision", default="main")
    plan.add_argument("--packed", action="store_true", help="keep 4-bit weights packed")

    args = parser.parse_args(argv)
    try:
        return {"show": _show, "plan": _plan}[args.command](args)
    except (SourceError, ValueError, ImportError, AttributeError) as error:
        print(f"zeroload: {error}", file=sys.stderr)
        return 1


def _show(args):
    if args.source.endswith(".zmap"):
        arrays = plan = Plan.open(args.source)
        print(plan)
        print(f"model class  {plan.meta.get('model_class')}")
        print(
            f"source       {plan.files[0].uri.rpartition('/')[0] if plan.files else '-'}"
        )
        print(f"to download  {sum(f.size for f in plan.files) / 1e9:.2f} GB at most")
        if plan.computed:
            print(f"computed     {', '.join(plan.computed)}")
    else:
        arrays = checkpoint = Checkpoint(args.source)
        stored = sum(f.size for f in checkpoint.files)
        print(f"{len(checkpoint)} tensors in {len(checkpoint.files)} files")
        print(f"stored       {stored / 1e9:.2f} GB")
        print(f"unpacked     {checkpoint.nbytes / 1e9:.2f} GB")
    sizes = Counter()
    for array in arrays.values():
        sizes[array.dtype.name] += array.nbytes
    for dtype, size in sizes.most_common():
        print(f"  {dtype:10} {size / 1e9:.2f} GB")
    if args.names:
        for name, array in arrays.items():
            print(f"{name}  {array.dtype.name}{list(array.shape)}")
    return 0


def _plan(args):
    from zeromodels.conversion.zeroload import loader

    module, _, name = args.model.partition(":")
    if not name:
        raise ValueError("Give the model as module:Class.")
    cls = getattr(importlib.import_module(module), name)
    plan = loader.compile(
        cls, args.source, args.revision, args.dtype, packed=args.packed
    )
    output = args.output or f"{os.path.basename(args.source.rstrip('/'))}.zmap"
    plan.save(output)
    print(f"{plan} -> {output} ({os.path.getsize(output) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
