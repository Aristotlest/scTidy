"""``python -m sctidy.resources`` command-line interface (argparse, stdlib only).

Subcommands: ``list``, ``status``, ``verify``, ``fetch`` and ``prune``. The
entry point :func:`main` returns an integer exit code (non-zero on verification
failure or a refused download) so it is directly testable.
"""
from __future__ import annotations

import argparse
import sys

from sctidy.resources import _api
from sctidy.resources._errors import ResourceError


def _print_frame(frame) -> None:
    import pandas as pd

    with pd.option_context("display.max_rows", None, "display.width", None,
                           "display.max_colwidth", 60):
        print(frame.to_string(index=False) if len(frame) else "(no resources)")


def _cmd_list(args) -> int:
    _print_frame(_api.list_resources(species=args.species, kind=args.kind))
    return 0


def _cmd_status(args) -> int:
    _print_frame(_api.resource_status(args.resource_id, cache_dir=args.cache_dir))
    return 0


def _cmd_verify(args) -> int:
    ids = [args.resource_id] if args.resource_id else [e["id"] for e in _api.load_resources()]
    failed = 0
    for rid in ids:
        report = _api.verify_resource(rid, cache_dir=args.cache_dir, full=args.full)
        for row in report:
            state = "ok" if row["ok"] else row.get("error", "FAILED")
            print(f"{rid}\t{row['filename']}\t{state}")
            if not row["ok"]:
                failed += 1
    return 1 if failed else 0


def _cmd_fetch(args) -> int:
    try:
        path = _api.fetch_resource(args.resource_id, species=args.species,
                                   cache_dir=args.cache_dir, force=args.force)
    except ResourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


def _cmd_prune(args) -> int:
    planned = _api.prune_cache(args.resource, keep=args.keep, cache_dir=args.cache_dir,
                               dry_run=not args.yes)
    if not planned:
        print("nothing to prune")
        return 0
    verb = "removed" if args.yes else "would remove"
    for item in planned:
        print(f"{verb}\t{item['id']}\t{item['version']}\t{item['path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``sctidy.resources`` argument parser."""
    parser = argparse.ArgumentParser(prog="python -m sctidy.resources", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list manifest resources")
    p_list.add_argument("--species", choices=["human", "mouse"], default=None)
    p_list.add_argument("--kind", default=None)
    p_list.set_defaults(func=_cmd_list)

    p_status = sub.add_parser("status", help="show cache/bundled/missing status")
    p_status.add_argument("resource_id", nargs="?", default=None)
    p_status.add_argument("--cache-dir", dest="cache_dir", default=None)
    p_status.set_defaults(func=_cmd_status)

    p_verify = sub.add_parser("verify", help="verify local files (non-zero exit on mismatch or missing)")
    p_verify.add_argument("resource_id", nargs="?", default=None)
    p_verify.add_argument("--cache-dir", dest="cache_dir", default=None)
    p_verify.add_argument("--full", action="store_true", help="force full re-hash")
    p_verify.set_defaults(func=_cmd_verify)

    p_fetch = sub.add_parser("fetch", help="download a resource into the cache")
    p_fetch.add_argument("resource_id")
    p_fetch.add_argument("--species", choices=["human", "mouse"], default=None)
    p_fetch.add_argument("--cache-dir", dest="cache_dir", default=None)
    p_fetch.add_argument("--force", action="store_true")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_prune = sub.add_parser("prune", help="remove old cached versions (dry-run by default)")
    p_prune.add_argument("--resource", default=None)
    p_prune.add_argument("--keep", type=int, default=2)
    p_prune.add_argument("--cache-dir", dest="cache_dir", default=None)
    p_prune.add_argument("--yes", action="store_true", help="actually delete")
    p_prune.set_defaults(func=_cmd_prune)
    return parser


def main(argv=None) -> int:
    """Run the resource CLI; return the process exit code.

    Parameters
    ----------
    argv : default None
        Argument list (excluding the program name); ``None`` uses ``sys.argv``.

    Returns
    -------
    ``int`` exit code: 0 on success, non-zero on verification failure or a
    refused/failed download.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ResourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
