"""Run the stale examples of a documentation build on worker processes.

`mkdocs-gallery` runs every stale example one after the other in the process of the build. This pass runs them first on
a pool of worker processes. Each worker loads the configuration once and then runs examples one after the other, as
the serial pass does, and it writes the page, the images, and the checksum of each example, so the serial pass of
`mkdocs-gallery` finds them up to date.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import importlib
import logging
import multiprocessing
import os
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from mkdocs_gallery.gen_data_model import AllInformation, GalleryBase, GalleryScript
from mkdocs_gallery.gen_single import generate_file_md

JOBS_VARIABLE = 'SKCOMPLEX_GALLERY_JOBS'
THREADS_VARIABLES = ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS')
WORKER_VARIABLE = 'SKCOMPLEX_GALLERY_WORKER'
GALLERY_PLUGIN = 'gallery'
FEWEST_PARALLEL = 2
LOGGER = logging.getLogger('mkdocs.plugins.skcomplex_gallery')
WORKER: dict[str, Any] = {}


def gallery_jobs(environment: Mapping[str, str]) -> int:
    """Return the number of worker processes of a documentation build.

    It is `SKCOMPLEX_GALLERY_JOBS`, or half the CPUs.

    Args:
        environment:
            The environment of the build.

    Returns:
        jobs:
            The number of workers, at least 1.

    Examples:
        >>> from gallery_tools import gallery_jobs
        >>> gallery_jobs({'SKCOMPLEX_GALLERY_JOBS': '3'})
        3
    """
    default = max(1, (os.cpu_count() or 2) // 2)
    return max(1, int(environment.get(JOBS_VARIABLE, default)))


def is_worker(environment: Mapping[str, str]) -> bool:
    """Check whether the process is a worker of the parallel pass.

    Args:
        environment:
            The environment of the process.

    Returns:
        worker:
            Whether it runs one example for a build.

    Examples:
        >>> from gallery_tools import is_worker
        >>> is_worker({})
        False
    """
    return environment.get(WORKER_VARIABLE, '') == '1'


def _redirect_mkdocs() -> None:
    """Redirect the imports of `mkdocs` to properdocs, which builds the documentation.

    A worker process starts without the redirection, and the plugins it loads would otherwise subclass the classes of
    `mkdocs` instead of those of properdocs.
    """
    importlib.import_module('properdocs.replacement')


def _scripts_of(gallery: GalleryBase) -> list[GalleryScript]:
    """Return the scripts of a gallery and of its subsections."""
    scripts = list(gallery.scripts)
    for subsection in getattr(gallery, 'subsections', ()):
        scripts += _scripts_of(subsection)
    return scripts


def _make_folders(gallery: GalleryBase) -> None:
    """Make the folders a gallery and its subsections write their pages and images to."""
    for folder in (gallery.generated_dir, gallery.images_dir, gallery.thumb_dir):
        folder.mkdir(parents=True, exist_ok=True)
    for subsection in getattr(gallery, 'subsections', ()):
        _make_folders(subsection)


def _all_scripts(
    gallery_conf: dict[str, Any],
    mkdocs_conf: Mapping[str, Any],
) -> tuple[AllInformation, list[GalleryScript]]:
    """Return the galleries of a build and every script they hold.

    The scripts refer to their galleries weakly, so the caller keeps the galleries while it uses the scripts.
    """
    information = AllInformation.from_cfg(gallery_conf, mkdocs_conf)
    information.collect_script_files()
    return information, [script for gallery in information.galleries for script in _scripts_of(gallery)]


def stale_scripts(gallery_conf: dict[str, Any], mkdocs_conf: Mapping[str, Any]) -> list[Path]:
    """Return the scripts the serial pass of `mkdocs-gallery` would run.

    They are the executable examples whose source differs from their checksum file.

    Args:
        gallery_conf:
            The parsed configuration of `mkdocs-gallery`.

        mkdocs_conf:
            The configuration of the documentation.

    Returns:
        scripts:
            The source files of the stale examples.
    """
    _information, scripts = _all_scripts(gallery_conf, mkdocs_conf)
    return [
        Path(script.src_py_file)
        for script in scripts
        if script.is_executable_example() and script.has_changed_wrt_persisted_md5()
    ]


def _start_worker(config_file: str, threads: int) -> None:
    """Load the configuration of the documentation and of the gallery in a worker.

    The worker shares the processors with the other workers, so it gives its examples a share of the threads.
    """
    os.environ[WORKER_VARIABLE] = '1'
    _redirect_mkdocs()
    for variable in THREADS_VARIABLES:
        os.environ[variable] = str(threads)
    from properdocs.config import load_config

    config = load_config(config_file=config_file)
    plugin = config.plugins[GALLERY_PLUGIN]
    plugin.on_config(config)
    information, scripts = _all_scripts(plugin.config, config)
    for gallery in information.galleries:
        _make_folders(gallery)
    WORKER['information'] = information
    WORKER['scripts'] = {Path(script.src_py_file): script for script in scripts}


def _generate(source: str) -> None:
    """Generate the page of one example in a worker, as the serial pass would."""
    generate_file_md(WORKER['scripts'][Path(source)])


def run_stale(config_file: Path, scripts: list[Path], jobs: int) -> None:
    """Generate the pages of stale examples on a pool of worker processes.

    An example whose run fails keeps the error page the worker wrote, and the
    build then forgets its checksum, so the serial pass runs it again and reports the error. A worker that fails
    itself is logged, and its example stays stale for the serial pass.

    Args:
        config_file:
            The configuration file of the documentation.

        scripts:
            The source files of the stale examples.

        jobs:
            The number of worker processes.
    """
    if jobs < FEWEST_PARALLEL or len(scripts) < FEWEST_PARALLEL:
        return
    start = time.perf_counter()
    threads = max(1, (os.cpu_count() or jobs) // jobs)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(scripts)),
        mp_context=context,
        initializer=_start_worker,
        initargs=(str(config_file), threads),
    ) as executor:
        futures = [executor.submit(_generate, str(script)) for script in scripts]
        errors = [(script, future.exception()) for script, future in zip(scripts, futures, strict=True)]
    LOGGER.info(
        'Ran %d stale gallery examples on %d workers in %.0f s.',
        len(scripts),
        jobs,
        time.perf_counter() - start,
    )
    for script, error in errors:
        if error is not None:
            LOGGER.warning(
                'The worker of %s failed, so the build runs it again: %r',
                script.name,
                error,
                exc_info=error,
            )
