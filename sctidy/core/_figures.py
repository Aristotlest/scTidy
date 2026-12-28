"""Save size of the plotnine figures returned by public scTidy functions (private).

- ``ggplot``: plotnine's ``save`` refuses a width or height above 25 inches unless
  ``limitsize=False`` is passed (``plotnine.options.limitsize``, default True). Dot plots,
  heatmaps and multi-panel figures of many genes or groups legitimately exceed that, so a
  returned ggplot gets a subclass whose ``save`` (and ``save_helper``) default to
  ``limitsize=False``; an explicit ``limitsize=True`` keeps plotnine's check.
- composition (``Beside``, ``Stack``, ...): plotnine 0.15 ``Compose.save`` ignores
  ``width``/``height``, so a returned composition gets a subclass whose ``save`` accepts
  ``width``, ``height`` and ``units`` (both or neither, like ``ggplot.save``) and applies them
  as ``& theme(figure_size=...)``. It saves a copy without the state of an earlier draw, so a
  composition can be shown and then saved. Compositions never had a size limit;
  ``limitsize=True`` checks 25 inches like ``ggplot.save``. ``composition + theme(figure_size=...)``
  sizes the whole figure: plotnine adds a ``+`` operand to the last plot only, and a figure size
  on one plot made the panels differ in size; the size now goes to every plot (as with ``&``)
  and the other elements of that theme still go to the last plot. Compositions whose ``save``
  already takes ``width`` (the spatial composition) are left as they are.

Each subclass keeps the original class name, survives ``+``, ``&``, ``*`` (plotnine
deep-copies with ``self.__class__``) and tracks notebook display locally; global options are
not touched. The conversion is applied by the public-function wrapper
(:func:`sctidy.core._threads.single_threaded`) to the result and to the figures nested in a
returned dict, list or tuple; the objects are changed in place (their class).
"""
import inspect
import sys

__all__ = ['unlimited_save']

#: Base class -> its converted subclass.
_CLASSES = {}
_LIMIT = 25


def _ggplot_class(base):
    def save_helper(self, *args, limitsize=None, **kwargs):
        # None (not given) -> no 25-inch limit; an explicit True keeps plotnine's check.
        return super(cls, self).save_helper(*args, limitsize=bool(limitsize), **kwargs)

    save_helper.__doc__ = base.save_helper.__doc__
    cls = type(base.__name__, (base,), {'save_helper': save_helper, '__module__': __name__,
                                        '__doc__': base.__doc__})
    return cls


def _undrawn(composition):
    """``composition`` (a fresh copy) without the figure state of an earlier draw.

    plotnine 0.15 keeps ``figure``/``axs``/``plotspecs`` across draws and deep copies; saving
    a composition that was drawn before (e.g. shown in a notebook) then fails with a KeyError
    in the layout engine. The spatial composition's own ``draw`` clears the same state.
    """
    from plotnine import ggplot

    def clear(item):
        for key in ('figure', 'axs', '_gridspec', 'gridspec', 'plotspecs'):
            item.__dict__.pop(key, None)
        if not isinstance(item, ggplot):
            for child in item:
                if child is not None:
                    clear(child)
    clear(composition)
    return composition


def _compose_class(base):
    def save(self, filename, format=None, dpi=None, *, width=None, height=None, units='in',
             limitsize=False, verbose=True, **kwargs):
        """Save the composition; ``width``/``height`` (in ``units``: in, cm, mm) set its size.

        Without them the size is the composition's own (``& theme(figure_size=(w, h))``).
        ``limitsize=True`` refuses more than 25 inches, as ``ggplot.save`` does by default.
        """
        from copy import deepcopy
        from plotnine import theme
        from plotnine._utils import to_inches
        from plotnine.exceptions import PlotnineError
        from sctidy.core.object_display import _untracked_copies
        if (width is None) != (height is None):
            raise PlotnineError('You must specify both width and height')
        if width is not None:
            size = (to_inches(width, units), to_inches(height, units))
            if limitsize and max(size) > _LIMIT:
                raise PlotnineError(f'Dimensions (width={size[0]}, height={size[1]}) exceed '
                                    f'{_LIMIT} inches; use limitsize=False')
        with _untracked_copies():
            target = deepcopy(self) if width is None else self & theme(figure_size=size)    # a deep copy
            return super(cls, _undrawn(target)).save(filename, format=format, dpi=dpi, **kwargs)

    def __add__(self, rhs):
        # plotnine adds rhs to the last plot only; a figure_size there makes the panels lay
        # out for different figure sizes. The size goes to every plot (as with &), the rest
        # of a partial theme to the last plot as before.
        from copy import deepcopy
        from plotnine import theme
        if isinstance(rhs, theme) and not rhs.complete and 'figure_size' in rhs.themeables:
            size = rhs.themeables['figure_size'].properties['value']
            rest = deepcopy(rhs)
            del rest.themeables['figure_size']
            out = self & theme(figure_size=size)
            return super(cls, out).__add__(rest) if rest.themeables else out
        return super(cls, self).__add__(rhs)

    cls = type(base.__name__, (base,), {'save': save, '__add__': __add__,
                                        '__module__': __name__, '__doc__': base.__doc__})
    return cls


def _subclass(base, make):
    cls = _CLASSES.get(base)
    if cls is None:
        from sctidy.core._plot_display import _plot_display
        cls = _CLASSES[base] = _plot_display(make(base), default_copy=True)
        # Picklable by reference (sctidy.core._figures.<name>) for plotnine's own classes; the
        # local plot classes of scTidy modules were not picklable before either.
        if base.__module__.startswith('plotnine.') and '<locals>' not in base.__qualname__:
            globals()[base.__name__] = cls
    return cls


def _convert(value, ggplot, compose):
    kind = type(value)
    if kind in _CLASSES.values():
        return
    if isinstance(value, ggplot):
        value.__class__ = _subclass(kind, _ggplot_class)
    elif isinstance(value, compose):
        if 'width' not in inspect.signature(kind.save).parameters:
            value.__class__ = _subclass(kind, _compose_class)
    elif isinstance(value, dict):
        for item in value.values():
            _convert(item, ggplot, compose)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _convert(item, ggplot, compose)


def unlimited_save(result):
    """``result`` with each returned plotnine figure saving at any requested size."""
    module = sys.modules.get('plotnine')
    if module is not None:                   # otherwise no figure can have been made
        from plotnine.composition import Compose
        _convert(result, module.ggplot, Compose)
    return result


def __getattr__(name):
    # Unpickling a saved figure in a new session, before any scTidy figure was returned.
    if name == 'ggplot':
        from plotnine import ggplot
        return _subclass(ggplot, _ggplot_class)
    if name[:1].isupper():
        import plotnine.composition as composition
        base = getattr(composition, name, None)
        if isinstance(base, type) and issubclass(base, composition.Compose):
            return _subclass(base, _compose_class)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
