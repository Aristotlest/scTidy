"""Run one step per sample and report each distinct warning once, with the sample names."""
import warnings

from sctidy._utils.paths import SKIP_PACKAGE_FRAMES


def _once_per_sample(items, step):
    """``{name: step(name, value)}`` for ``(name, value)`` in ``items``, in order.

    Warnings raised by the steps are collected and, after the last sample (or when a step
    raises), each distinct (category, message) is issued once, followed by the names of the
    samples that raised it. The caller's warning filters apply to the re-issued warnings.
    """
    results, seen = {}, {}
    try:
        for name, value in items:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    results[name] = step(name, value)
                finally:
                    for w in caught:
                        names = seen.setdefault((w.category, str(w.message)), [])
                        if name not in names:
                            names.append(name)
    finally:
        for (category, message), names in seen.items():
            warnings.warn(f'{message} [samples: {", ".join(map(str, names))}]', category,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return results
