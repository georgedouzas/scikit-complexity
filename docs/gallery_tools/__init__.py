"""Build the system gallery.

It runs the examples, captures their Rerun thumbnails, and checks, caches, and scrapes them.
"""

from ._build import GalleryBuild, build_from_environment
from ._cache import ScreenshotCache, cache_key
from ._capture import (
    CAPTURERS,
    Capturer,
    NativeCapturer,
    WebCapturer,
    capture_thumbnail,
    first_view,
    thumbnail_blueprint,
)
from ._checks import (
    caption_series,
    encode_png,
    find_problems,
    has_bands,
    has_light_chrome,
    has_notification,
    is_blank,
    is_placeholder,
    missing_series,
    trim_border,
    view_boxes,
)
from ._errors import GalleryError, GalleryWarning
from ._examples import (
    Example,
    check_budget,
    find_examples,
    gallery_interval,
    script_sources,
    shared_modules,
)
from ._parallel import gallery_jobs, is_worker, run_stale, stale_scripts
from ._runner import RunReport, run_example, run_examples, summarize
from ._scraper import EMBED_CLASS, RerunScraper, images_markdown
from ._screenshots import finished_observers, thumbnail_of
from ._settings import BACKENDS, DEFAULT_BACKEND, Budget, CaptureSettings
from ._signatures import plot_signature, plot_signatures

__all__: list[str] = [
    'BACKENDS',
    'CAPTURERS',
    'DEFAULT_BACKEND',
    'EMBED_CLASS',
    'Budget',
    'CaptureSettings',
    'Capturer',
    'Example',
    'GalleryBuild',
    'GalleryError',
    'GalleryWarning',
    'NativeCapturer',
    'RerunScraper',
    'RunReport',
    'ScreenshotCache',
    'WebCapturer',
    'build_from_environment',
    'cache_key',
    'caption_series',
    'capture_thumbnail',
    'check_budget',
    'encode_png',
    'find_examples',
    'find_problems',
    'finished_observers',
    'first_view',
    'gallery_interval',
    'gallery_jobs',
    'has_bands',
    'has_light_chrome',
    'has_notification',
    'images_markdown',
    'is_blank',
    'is_placeholder',
    'is_worker',
    'missing_series',
    'plot_signature',
    'plot_signatures',
    'run_example',
    'run_examples',
    'run_stale',
    'script_sources',
    'shared_modules',
    'stale_scripts',
    'summarize',
    'thumbnail_blueprint',
    'thumbnail_of',
    'trim_border',
    'view_boxes',
]
