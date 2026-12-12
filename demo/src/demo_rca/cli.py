"""Command-line entry point for the RCA demonstration."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from demo_rca.graph import RCADemoService
from demo_rca.offline import use_stub_nemo_model


async def _run(args: argparse.Namespace) -> int:
    service = RCADemoService(config_paths=args.config, profile=args.profile)
    try:
        result = await service.run(args.message)
    finally:
        await service.close()
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"status: {result.get('status')}")
        print(f"reason: {result.get('reason_code')}")
        print(result.get("response", ""))
        if args.trace:
            print("\nGuardrail trace:")
            print(json.dumps(result.get("guardrail_trace", []), indent=2, default=str))
    return 0 if result.get("status") == "completed" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the guardrailed RCA demo agent")
    parser.add_argument("message", help="RCA question to investigate")
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        help="agent policy file, repeatable and loaded after the packaged base",
    )
    parser.add_argument("--profile", default="rca-readonly")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--offline", action="store_true", help="run the demo with a simulated model"
    )
    args = parser.parse_args()
    if args.offline:
        print("offline: guardrail model decisions are simulated", file=sys.stderr)
    with use_stub_nemo_model() if args.offline else nullcontext():
        return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
