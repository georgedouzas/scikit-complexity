"""Run the gallery examples from the command line."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path

from gallery_tools import (
    BACKENDS,
    DEFAULT_BACKEND,
    Budget,
    GalleryBuild,
    run_examples,
    summarize,
)

DOCS = Path(str(files('gallery_tools'))).parent
EXAMPLES = DOCS / 'examples'
GALLERY = DOCS / 'generated' / 'gallery'


def _run(arguments: argparse.Namespace) -> int:
    """Run the selected examples in parallel.

    Their screenshots are captured into the cache.
    """
    build = GalleryBuild(
        EXAMPLES,
        GALLERY,
        run_all=arguments.all,
        backend=arguments.backend,
        capture=not arguments.no_capture,
    )
    examples = build.selected()
    if arguments.field:
        examples = [example for example in examples if example.path.relative_to(EXAMPLES).parts[0] == arguments.field]
    if arguments.names:
        examples = [example for example in examples if example.system in arguments.names]
    reports = run_examples(examples, build, Budget(), arguments.jobs)
    sys.stdout.write(f'{summarize(reports)}\n')
    return 1 if any(report.error for report in reports) else 0


def main() -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog='gallery_tools', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='run examples and capture their screenshots into the cache')
    run.add_argument('names', nargs='*', help='the systems to run, all selected ones by default')
    run.add_argument('--backend', choices=BACKENDS, default=DEFAULT_BACKEND, help='the capture backend')
    run.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='the number of processes')
    run.add_argument('--all', action='store_true', help='run every example, not only the sample')
    run.add_argument('--field', help='run the examples of one field only, such as physics')
    run.add_argument('--no-capture', action='store_true', help='run the scripts and their checks without screenshots')
    run.set_defaults(handler=_run)
    arguments = parser.parse_args()
    return int(arguments.handler(arguments))


if __name__ == '__main__':
    sys.exit(main())
