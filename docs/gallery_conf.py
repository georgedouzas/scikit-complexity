"""Configure `mkdocs-gallery`.

The configuration puts the Rerun scraper before the Matplotlib one, and sets the examples to run and the stale examples.
The Rerun scraper comes first, so the Rerun screenshot is image 1 of every example, which `mkdocs-gallery` takes as the
thumbnail by default, and the analysis figures follow it. The scraper also resets before every example, so it times the
whole script and writes its recording to a temporary folder of the run.
"""

import os
from importlib.resources import files
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from gallery_tools import RerunScraper, build_from_environment, is_worker

BUILD = build_from_environment(Path(str(files('gallery_tools'))).parent)
SCRAPER = RerunScraper(BUILD.backend, BUILD.gallery / '_cache', BUILD.settings)
BUILD.add_shared_path()


def quiet_show(gallery_conf: dict[str, Any], file: Path) -> None:
    """Make `plt.show` do nothing while an example runs.

    The build draws on Agg and scrapes the figures itself. The examples end with `plt.show()` so they open windows when
    run directly. On Agg it would warn into the output.

    Args:
        gallery_conf:
            The gallery configuration.

        file:
            The example about to run.
    """
    plt.show = lambda *_, **__: None


# A worker of the parallel pass runs one example the build already marked, so it marks none itself.
if not is_worker(os.environ):
    BUILD.mark_stale()

conf = {
    'image_scrapers': (SCRAPER, 'matplotlib'),
    'filename_pattern': BUILD.filename_pattern(),
    'ignore_pattern': BUILD.ignore_pattern(),
    'reset_modules': ('matplotlib', quiet_show, SCRAPER.begin),
    'thumbnail_size': (400, 280),
    'show_memory': False,
    'min_reported_time': 1,
}
