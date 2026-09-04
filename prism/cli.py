from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("prism")
    ap.add_argument("stage", choices=["generate", "score", "sample", "label",
                                      "evaluate", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", nargs="*", default=[])
    args = ap.parse_args(argv)

    from .config import Config, apply_overrides

    cfg = apply_overrides(Config.load(args.config), args.overrides)

    from . import pipeline as P

    stages = {"generate": P.stage_generate, "score": P.stage_score,
              "sample": P.stage_sample, "label": P.stage_label,
              "evaluate": P.stage_evaluate}
    if args.stage == "run":
        for name in ("generate", "score", "label", "evaluate"):
            stages[name](cfg)
    else:
        stages[args.stage](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
