"""Regenerate docs/CLI.md from the argparse definitions: python scripts/gen_cli_docs.py > docs/CLI.md"""
import argparse
import os

from neuralfoundry.cli import build_parser

os.environ["COLUMNS"] = "110"


def walk(parser: argparse.ArgumentParser, path: list[str], out: list[str]) -> None:
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if path:
        out.append(f"### `{' '.join(path)}`\n\n```\n{parser.format_help().rstrip()}\n```\n")
    for s in subs:
        for name, sp in s.choices.items():
            walk(sp, [*path, name], out)


def main() -> None:
    ap = build_parser()
    out = ["# CLI reference\n",
           "Generated from the parser with `python scripts/gen_cli_docs.py > docs/CLI.md`.\n",
           "Global options go before the command: `nf --workspace PATH --json <command> ...`.\n",
           "Exit codes: `0` ok, `2` invalid input, spec or unknown id, `3` a job failed, "
           "`4` blocked (holdout already used, integrity failure, export parity, budget, refused cohort).\n",
           f"## `nf`\n\n```\n{ap.format_help().rstrip()}\n```\n", "## Commands\n"]
    walk(ap, [], out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
