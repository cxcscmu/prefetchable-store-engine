"""Command line of the trainers in this folder.

Each trainer is configured as it was run: by environment variables read at the top of the script (hyperparameters,
variants, data sizes, evaluation cells), with the defaults that produced the published files. The paths and names a
run writes to or reads from are command-line flags; a flag sets the variable the script reads, so
`--run-dir D` is the same as `RUN_DIR=D`. `--help` prints the script's description, its flags and every environment
setting the script reads with its default (taken from the source, so the list is always complete).
"""
import argparse
import os
import re
import sys

_SETTING = re.compile(r"""(?:\bE|os\.environ\.get)\(\s*["']([A-Z][A-Z0-9_]*)["']\s*(?:,\s*((?:[^()]|\([^()]*\))*))?\)""")


def settings(path):
    """[(NAME, default expression or None)] for every E("NAME", default) / os.environ.get("NAME", default) in a file"""
    seen, out = set(), []
    for m in _SETTING.finditer(open(path, encoding="utf-8").read()):
        name, default = m.group(1), m.group(2)
        if name in seen:
            continue
        seen.add(name)
        out.append((name, " ".join(default.split()) if default else None))
    return out


def parse(doc, script, flags, argv=None):
    """flags: [(flag, VARIABLE, default or None, help)]. Parses the command line, puts every flag that was given (or has a
    default) into os.environ[VARIABLE] unless the variable is already set, and returns the parsed namespace."""
    lines = []
    for name, default in settings(script):
        d = "unset" if default is None else default
        lines.append(f"  {name:<22} {d[:96]}")
    epilog = "settings (environment variables, defaults as written in the script):\n" + "\n".join(lines)
    ap = argparse.ArgumentParser(prog=os.path.basename(script), description=doc, epilog=epilog,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, var, default, hlp in flags:
        ap.add_argument(flag, dest=var, default=None, metavar=var,
                        help=f"{hlp} (sets {var}" + (f"; default {default})" if default is not None else ")"))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    for flag, var, default, _ in flags:
        v = getattr(a, var)
        if v is not None:
            os.environ[var] = v
        elif default is not None and var not in os.environ:
            os.environ[var] = default
    return a
