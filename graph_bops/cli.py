"""Command-line entry points for the CPU prototype."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .engine import System, optimize
from .experiment import run
from .graph import build_graph
from .quantum import from_qasm, to_qasm, verify


def main(argv=None):
    p = argparse.ArgumentParser(prog="graph-bops")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("study", help="Train, reload and evaluate all configured models")
    s.add_argument("--config", type=Path, default=Path("configs/tiny.json"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--mode", choices=("off","wire","safe","shuffled","capacity"),
                   help="Run a single configuration")
    s = sub.add_parser("optimize", help="Generate and verify candidates for a QASM 2 circuit")
    s.add_argument("checkpoint", type=Path)
    s.add_argument("source", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--depth", type=int, help="Grid width in columns (default at least 16)")
    s.add_argument("--nfe",type=int,default=8)
    s.add_argument("--candidates",type=int,default=4)
    s.add_argument("--seed",type=int,default=6701)
    s = sub.add_parser("verify", help="Check equivalence under the acceptance policy")
    s.add_argument("source",type=Path)
    s.add_argument("candidate",type=Path)
    s = sub.add_parser("inspect-graph", help="Export typed source dependency metadata")
    s.add_argument("source",type=Path)
    s.add_argument("--mode",default="wire",choices=("wire","safe","shuffled","capacity"))
    args = p.parse_args(argv)
    if args.command == "study":
        cfg = json.loads(args.config.read_text())
        if args.mode:
            cfg["modes"] = [args.mode]
        run(cfg,args.out)
        return
    source = from_qasm(args.source.read_text())
    if args.command == "verify":
        verdict = verify(source,from_qasm(args.candidate.read_text()))
        print(verdict)
        if verdict != "equivalent":
            raise SystemExit(1 if verdict == "inequivalent" else 2)
    elif args.command == "inspect-graph":
        graph = build_graph(source,args.mode)
        def encode(obj):
            if hasattr(obj,"tolist"):
                return obj.tolist()
            return asdict(obj)
        print(json.dumps(graph,default=encode,indent=2))
    else:
        result = optimize(System.load(args.checkpoint), source,
                          max(16,source.depth) if args.depth is None else args.depth,
                          args.nfe,args.candidates,args.seed)
        args.out.write_text(to_qasm(result.circuit))
        print(json.dumps(dict(source_gates=source.size,returned_gates=result.circuit.size,
                             **result.times,attempts=result.attempts),indent=2))


if __name__ == "__main__":
    main()
