"""Command line: generate | run | serve."""
from __future__ import annotations

import argparse
from pathlib import Path

from .simulate import SimConfig, generate_to_disk


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="yubival", description="Illiquid bond valuation with calibrated uncertainty")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic market (CSV inputs + truth.npz)")
    g.add_argument("--out", type=Path, default=Path("data/sample"))
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--issuers", type=int, default=160)
    g.add_argument("--days", type=int, default=500)
    g.add_argument("--rate-shock-bps", type=float, default=60.0)

    r = sub.add_parser("run", help="fit, backtest, evaluate, write report")
    r.add_argument("--data", type=Path, default=Path("data/sample"))
    r.add_argument("--out", type=Path, default=Path("output"))
    r.add_argument("--seed", type=int, default=7, help="used only if --data has to be generated")
    r.add_argument("--no-bench", action="store_true")
    r.add_argument("--no-compare", action="store_true", help="skip the MAPIE competitor run")

    s = sub.add_parser("serve", help="serve the fitted engine over HTTP")
    s.add_argument("--engine", type=Path, default=Path("output/engine.pkl"))
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    if a.cmd == "generate":
        generate_to_disk(SimConfig(seed=a.seed, n_issuers=a.issuers, n_days=a.days, rate_shock_bps=a.rate_shock_bps), a.out)
        print(f"wrote synthetic market to {a.out}")
    elif a.cmd == "run":
        from .pipeline import run
        run(a.data, a.out, SimConfig(seed=a.seed), bench=not a.no_bench, compare=not a.no_compare)
    elif a.cmd == "serve":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(a.engine), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
