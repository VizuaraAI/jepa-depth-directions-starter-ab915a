"""Command line entry points; the notebooks call the same functions.

  python -m depthdirs prepare  --pkl path/to/nyuv2_snorm_all.pkl
  python -m depthdirs cache    --model dinov2
  python -m depthdirs train    --model dinov2 [--layer all4] [--seed 8]
  python -m depthdirs subspace --model dinov2 [--layer all4] [--seed 8]
  python -m depthdirs report
"""
import argparse

import torch

from . import cache, config, data, probe, report, subspace


def main() -> None:
    parser = argparse.ArgumentParser(prog="depthdirs", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "cache", "train", "subspace", "report"])
    parser.add_argument("--config", default=config.REPO / "configs" / "default.yaml")
    parser.add_argument("--model", default="all", help="dinov2, mae, ijepa, vjepa2 or all")
    parser.add_argument("--layer", default="every", help="for example L6 or all4; default: every probe")
    parser.add_argument("--seed", type=int, action="append", help="can be given several times")
    parser.add_argument("--pkl", help="path to nyuv2_snorm_all.pkl (prepare only)")
    args = parser.parse_args()

    cfg = config.load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.step == "prepare":
        if not args.pkl:
            parser.error("prepare needs --pkl")
        data.prepare(cfg, args.pkl)
        return
    if args.step == "report":
        report.make_all(cfg)
        return

    for model in cfg["models"] if args.model == "all" else [args.model]:
        splits = {"cache": data.SPLITS, "train": ("train",), "subspace": ("test",)}[args.step]
        cache.ensure_cache(cfg, model, device, splits)
        if args.step == "cache":
            continue
        for seed in args.seed or cfg["seeds"]:
            for layer in probe.layer_names(model) if args.layer == "every" else [args.layer]:
                if args.step == "train":
                    probe.train_probe(cfg, model, layer, seed, device)
                else:
                    subspace.subspace_test(cfg, model, layer, seed, device)
                    if layer == probe.ALL:
                        subspace.save_layer_share(cfg, model, seed, device)


if __name__ == "__main__":
    main()
