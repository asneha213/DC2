"""Small, dependency-light dispatcher for manuscript section entry points."""
import argparse
import importlib
import inspect
import json
import runpy
import sys
from pathlib import Path


def main(section, argv=None):
    parser = argparse.ArgumentParser(description=section["title"], epilog=section["note"])
    parser.add_argument("action", nargs="?", default="describe", choices=["describe", "source", *section["actions"]])
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments forwarded to the selected workflow; use ACTION --help.")
    args = parser.parse_args(argv)
    rest = args.arguments
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if args.action == "describe":
        if rest:
            parser.error("describe takes no arguments")
        print(json.dumps(section, indent=2))
        return
    if args.action == "source":
        if rest:
            parser.error("source takes no arguments")
        for module, symbol in section["components"]:
            obj = getattr(importlib.import_module(module), symbol)
            print(f"\n# {module}.{symbol} ({inspect.getsourcefile(obj)})\n")
            print(inspect.getsource(obj))
        return
    action = section["actions"][args.action]
    if "function" in action:
        if rest == ["--help"]:
            print(f"{args.action}: call {action['module']}.{action['function']}() using its documented saved inputs; takes no command-line arguments.")
            return
        if rest:
            parser.error(f"{args.action} takes no arguments")
        return getattr(importlib.import_module(action["module"]), action["function"])()
    before = sys.argv
    try:
        sys.argv = [action["module"], *action["args"], *rest]
        return runpy.run_module(action["module"], run_name="__main__", alter_sys=True)
    finally:
        sys.argv = before
