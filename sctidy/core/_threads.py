"""Single-threaded execution scope for the public API of this release.

Every public scTidy function runs inside :func:`single_thread`, which limits
BLAS/OpenMP thread pools (threadpoolctl), numba and, when it is already
imported, torch to one thread, and restores the caller's settings on exit.
Nested entries are no-ops. External vendor executables (Cell Ranger, STAR,
Space Ranger, SAW) run as subprocesses and keep their own core settings.

Wheels bundle their own BLAS/OpenMP runtimes, which are loaded lazily on first
import. One ``ThreadpoolController`` is created lazily and reused; it is only
rebuilt when new shared libraries have been loaded since the last scan, so
runtimes imported after the first call are limited as well.
"""
import ctypes
import functools
import numbers
import sys
import threading
from contextlib import contextmanager
from sctidy.core import history as _history
from sctidy.core._figures import unlimited_save as _unlimited_save
from sctidy._utils.typing import Function

_local = threading.local()
_lock = threading.Lock()
_controller = None
_module_count = -1
_library_count = None
_active = 0
_limiters = []
_torch_saved = None
_numba = None


def _make_library_counter():
    """Return a cheap loaded-shared-object counter, or None if unavailable."""
    try:
        iterate = ctypes.CDLL(None).dl_iterate_phdr
    except (AttributeError, OSError):
        return None
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    found = [0]

    def visit(info, size, data):
        found[0] += 1
        return 0

    callback = callback_type(visit)

    def count():
        found[0] = 0
        iterate(callback, None)
        return found[0]
    return count


_count_libraries = _make_library_counter()


def _refresh_limits(force):
    """Limit BLAS/OpenMP pools to one thread; caller holds ``_lock``.

    ``force`` applies the limit even when no new library was loaded (first
    entry of a region). Each applied limiter is restored LIFO when the last
    active region exits.
    """
    global _controller, _module_count, _library_count
    modules = len(sys.modules)
    if _controller is not None and modules == _module_count:
        if force:
            _limiters.append(_controller.limit(limits=1))
        return
    _module_count = modules
    libraries = _count_libraries() if _count_libraries is not None else None
    if _controller is None or libraries is None or libraries != _library_count:
        from threadpoolctl import ThreadpoolController
        _controller = ThreadpoolController()
        _library_count = libraries
        force = True
    if force:
        _limiters.append(_controller.limit(limits=1))


def _limit_torch():
    """Limit torch intra-op threads if torch is already imported; never import it."""
    global _torch_saved
    if _torch_saved is not None:
        return
    torch = sys.modules.get('torch')
    if torch is None or not hasattr(torch, 'set_num_threads'):
        return
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    _torch_saved = saved


def _restore_process():
    """Restore process-wide pools after the last active region; caller holds ``_lock``."""
    global _torch_saved
    error = None
    while _limiters:
        try:
            _limiters.pop().restore_original_limits()
        except BaseException as exc:  # keep restoring the remaining pools
            error = error or exc
    if _torch_saved is not None:
        saved, _torch_saved = _torch_saved, None
        try:
            sys.modules['torch'].set_num_threads(saved)
        except BaseException as exc:
            error = error or exc
    if error is not None:
        raise error


def _enter():
    global _active, _numba
    depth = getattr(_local, 'depth', 0)
    if depth:
        _local.depth = depth + 1
        if len(sys.modules) != _module_count:
            # Libraries imported since the outer entry; the outermost exit restores them.
            with _lock:
                _refresh_limits(False)
                _limit_torch()
        return
    if _numba is None:
        import numba
        _numba = numba
    saved_numba = _numba.get_num_threads()  # thread-local in numba
    _numba.set_num_threads(1)
    try:
        with _lock:
            _active += 1
            try:
                _refresh_limits(True)
                _limit_torch()
            except BaseException:
                _active -= 1
                if not _active:
                    _restore_process()
                raise
    except BaseException:
        _numba.set_num_threads(saved_numba)
        raise
    _local.numba = saved_numba
    _local.depth = 1


def _exit():
    global _active
    depth = _local.depth - 1
    _local.depth = depth
    if depth:
        return
    try:
        with _lock:
            _active -= 1
            if not _active:
                _restore_process()
    finally:
        _numba.set_num_threads(_local.numba)


@contextmanager
def single_thread():
    """Run the enclosed block with BLAS/OpenMP, numba and torch limited to one thread.

    The caller's settings are restored on exit, including on exceptions.
    Nested entries are no-ops.
    """
    _enter()
    try:
        yield
    finally:
        _exit()


def single_threaded(function: Function) -> Function:
    """Decorator running ``function`` inside :func:`single_thread`.

    ``functools.wraps`` keeps the name, module, docstring, ``__wrapped__`` and
    hence ``inspect.signature`` of the wrapped function. The outermost
    successful call is reported to :mod:`sctidy.core.history`. A returned plotnine
    figure saves at any ``width``/``height`` (:mod:`sctidy.core._figures`). The annotations keep
    the parameter and return types of ``function`` visible to type checkers and
    IDEs (e.g. ``obj.run_pca(...)`` stays a ``sctidy_object``).
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        outermost = _history._enter_call()
        pending, before = (), None
        try:
            if outermost:  # native AnnData edits since the last step, stored with the result
                pending = _history._native_pending(args, kwargs)
                before = _history._input_summary(function, args, kwargs)
            _enter()
            try:
                result = function(*args, **kwargs)
            finally:
                _exit()
        finally:
            _history._leave_call()
        result = _unlimited_save(result)  # returned plotnine figures save at any size
        if outermost:  # only the outermost successful call is recorded
            _history._record_call(function, args, kwargs, result, pending, before)
        return result
    return wrapper


def require_single_thread(value, name):
    """Validate a worker/thread-count parameter; only a non-bool integral 1 is accepted."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and value == 1:
        return 1
    raise ValueError(f'{name}={value!r}: multi-threaded execution is not supported in this release; '
                     f'use {name}=1')
