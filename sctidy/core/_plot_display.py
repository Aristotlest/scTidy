"""Notebook display tracking for scTidy plotnine subclasses (private).

Shared by the plotting compatibility layer and the figure save wrappers in
:mod:`sctidy.core._figures`; imports only stdlib and core display state.
"""
from dis import get_instructions
from functools import cache, wraps
from inspect import signature
from sys import _getframe
from types import MemberDescriptorType

from sctidy.core.object_display import _active_displayhook, _inherit_shown, _note_shown


@cache
def _return_offsets(code):
    return frozenset(ins.offset for ins in get_instructions(code) if ins.opname == 'RETURN_VALUE')


def _native_layout_completion():
    """Defer the panel's display record until native Compose.draw returns normally."""
    frame = _getframe(2)
    if frame.f_code.co_name != '_draw_plots':
        return None

    from plotnine.composition import Beside, Compose, Stack

    caller = frame.f_back
    native_draw_codes = set()
    native_draw = Compose.draw
    while native_draw is not None:
        code = getattr(native_draw, '__code__', None)
        if code is not None:
            native_draw_codes.add(code)
        native_draw = getattr(native_draw, '__wrapped__', None)
    if (frame.f_code is Compose._draw_plots.__code__ and caller is not None
            and caller.f_code in native_draw_codes
            and type(caller.f_locals['self']) in (Beside, Stack) and caller.f_locals['show']):
        # Panels share the layout figure, but may return before a later panel
        # fails, and even plt.show() itself can fail. By displayhook time the
        # frame is at RETURN_VALUE only if drawing and showing both completed.
        # This keeps native composition types and save methods untouched, with
        # no plotnine or Matplotlib monkeypatching.
        offsets = _return_offsets(caller.f_code)

        def completed():
            nonlocal caller
            if caller is not None and caller.f_lasti in offsets:
                caller = None  # Once resolved, no need to retain the draw locals.
            return caller is None

        return completed
    return None


def _plot_display(cls=None, *, default_copy=False):
    """Track copies and explicit draws on scTidy subclasses, never plotnine itself."""
    if cls is None:
        return lambda cls: _plot_display(cls, default_copy=default_copy)
    draw = getattr(cls, 'draw', None)
    deep = getattr(cls, '__deepcopy__', None)
    shallow = getattr(cls, '__copy__', None)

    if draw is not None:
        try:
            draw_signature = signature(draw)
        except (TypeError, ValueError):
            draw_signature = None

        parameters = draw_signature.parameters if draw_signature else {}
        keyword_options = next((p.name for p in parameters.values() if p.kind is p.VAR_KEYWORD), None)
        show_parameter = parameters.get('show')
        explicit_show = (show_parameter is not None and show_parameter.name != keyword_options
                         and show_parameter.kind is not show_parameter.VAR_POSITIONAL)

        @wraps(draw)
        def draw_once(self, *args, **kwargs):
            figure = draw(self, *args, **kwargs)
            if _active_displayhook() is not None:
                try:
                    show = kwargs.get('show')
                    if draw_signature is not None:
                        bound = draw_signature.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        if explicit_show:
                            show = bound.arguments['show']
                        else:
                            show = bound.arguments.get(keyword_options, {}).get('show')
                    if show:
                        _note_shown(figure, figure=True)
                    elif (completed := _native_layout_completion()) is not None:
                        _note_shown(figure, figure=True, completed=completed)
                except Exception:
                    pass
            return figure

        cls.draw = draw_once

    if shallow is not None:
        @wraps(shallow)
        def copy_once(self, *args, **kwargs):
            return _inherit_shown(self, shallow(self, *args, **kwargs))
        cls.__copy__ = copy_once
    elif default_copy:
        def copy_once(self):
            # Preserve the default shallow state of the plotnine Python classes,
            # including inherited/private slots on their subclasses.
            kind = type(self)
            result = kind.__new__(kind)
            if hasattr(self, '__dict__'):
                vars(result).update(vars(self))
            for base in kind.__mro__:
                for slot in vars(base).values():
                    if isinstance(slot, MemberDescriptorType):
                        try:
                            value = slot.__get__(self)
                        except AttributeError:  # an uninitialized slot
                            continue
                        slot.__set__(result, value)
            return _inherit_shown(self, result)

        cls.__copy__ = copy_once

    if deep is not None:
        @wraps(deep)
        def deepcopy_once(self, *args, **kwargs):
            return _inherit_shown(self, deep(self, *args, **kwargs))

        cls.__deepcopy__ = deepcopy_once
    return cls


