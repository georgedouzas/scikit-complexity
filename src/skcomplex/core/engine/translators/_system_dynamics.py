"""Translate Vensim and XMILE files into the source of system modules."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from pathlib import Path
from types import ModuleType

from ..._tags import Tags
from ...base import BaseConfig
from ...errors import ValidationError
from ...extras import load_extra
from ._run_settings import _RunSettings

VENSIM_SUFFIX = '.mdl'
XMILE_SUFFIXES = ('.xmile', '.xml', '.stmx')
READER_MODULE = 'skcomplex.core.engine.translators._system_dynamics_reader'


class SystemDynamicsTranslator(BaseConfig[None, None]):
    """A translator of a Vensim or XMILE file into the source of a system module.

    It reads a stock and flow model saved by Vensim or Stella and writes the Python source of a system module that
    builds the same model, with the constants `START`, `UNTIL`, `DT`, and `SAVE_EVERY` and one system class named after
    the model, such as `GrowthSystem` for `growth.mdl`. The system class takes the constants of the file as keyword
    arguments, with the values of the file as defaults. The model becomes an element of the stocks and constants, one
    interaction whose rate laws move every flow out of the stock it leaves and into the stock it enters, after the
    table `FLOWS` of the module, and one interaction per remaining rate. The module imports only public names of the
    library. A model whose stocks all run over one subscript range becomes an
    element with one member per subscript. It brings population models, supply chains, and epidemic models of other
    tools into the library.

    Read more in the user guide, under Systems.

    Args:
        path:
            The path of a `.mdl`, `.xmile`, `.xml`, or `.stmx` file.

        name:
            The name of the element and the base of the name of its class, or `None` for the name of the file.

    Attributes:
        system_:
            The model PySD reads from the file.

        source_:
            The Python source of the system module.

        settings_:
            The run settings of the control section of the file, with the time `start` of the file at the start of
            a run, the length `until` of a run, the time step `dt`, and the time `save_every` between saved values.

    Raises:
        MissingExtraError:
            The extra `exchange` is not installed, raised by `prepare` and `apply`.

        ValidationError:
            The path names no file of a known format, or the name is not an identifier, raised by `prepare`. The file
            uses features without a counterpart, or names that clash, all of them listed, or its run length, time step,
            or saving interval is not positive, raised by `apply`.

    See Also:
        RateLaw: The law of a flow, whose mapping target gives each stock its sign.

    Examples:
        >>> import pathlib, tempfile
        >>> from skcomplex.core.engine.translators import SystemDynamicsTranslator
        >>> path = pathlib.Path(tempfile.mkdtemp()) / 'growth.mdl'
        >>> _ = path.write_text('Stock=INTEG(2*Stock,1)~~|INITIAL TIME=0~~|FINAL TIME=4~~|TIME STEP=1~~|SAVEPER=1~~|')
        >>> 'class GrowthSystem' in SystemDynamicsTranslator(path).prepare().apply().source_
        True
    """

    def __init__(self, path: str | Path, *, name: str | None = None) -> None:
        self.path = path
        self.name = name

    @staticmethod
    def _load_reader() -> ModuleType:
        """Return the module that reads and translates files with PySD.

        Returns:
            module:
                The module of the reader.

        Raises:
            MissingExtraError:
                The extra `exchange` is not installed.
        """
        return load_extra(READER_MODULE, 'exchange', 'SystemDynamicsTranslator')

    def _get_tags(self) -> Tags:
        """Return the tags of the translator, which needs the extra `exchange`."""
        return Tags(extras=frozenset({'exchange'}))

    def _prepare(self, context: None) -> None:
        """Read the abstract system of the file with the translator of PySD for its format."""
        path = Path(self.path)
        if path.suffix.lower() not in {VENSIM_SUFFIX, *XMILE_SUFFIXES}:
            error_msg = (
                f'The file {path} has an unknown format. Give a {VENSIM_SUFFIX} file or one of {XMILE_SUFFIXES}.'
            )
            raise ValidationError(error_msg)
        if not path.is_file():
            error_msg = f'The file {path} does not exist. Give the path of a system file.'
            raise ValidationError(error_msg)
        if self.name is not None and not self.name.isidentifier():
            error_msg = (
                f'The name {self.name!r} is not an identifier. Give a name of lower case letters, digits, and '
                "underscores, such as 'population', or None."
            )
            raise ValidationError(error_msg)
        reader = self._load_reader()._SystemDynamicsReader
        self.system_: object = reader.read(path, vensim=path.suffix.lower() == VENSIM_SUFFIX)

    @staticmethod
    def _check_settings(settings: _RunSettings) -> None:
        """Raise an error for a run length, time step, or saving interval not positive."""
        for name in ('until', 'dt', 'save_every'):
            value = getattr(settings, name)
            if not value > 0:
                error_msg = f'The run setting {name} is {value!r}. Give a positive number.'
                raise ValidationError(error_msg)

    def _apply(self, inputs: None) -> None:
        """Translate the abstract system.

        It sets the source of the module and the run settings.

        Args:
            inputs:
                Nothing, since the translator reads the file it prepared.

        Raises:
            ValidationError:
                The file has constructs without a counterpart, or names that clash, all of them listed, or its run
                length, time step, or saving interval is not positive.
        """
        problems: list[str] = []
        reader = self._load_reader()._SystemDynamicsReader(self.path, self.system_)
        source, settings = reader.translate(self.name, problems)
        if problems:
            listed = '\n'.join(f'- {problem}' for problem in dict.fromkeys(problems))
            error_msg = (
                f'The file {self.path} uses features that the library has no counterpart for, so it cannot be '
                f'translated:\n{listed}'
            )
            raise ValidationError(error_msg)
        self._check_settings(settings)
        self.settings_: _RunSettings = settings
        self.source_ = source
