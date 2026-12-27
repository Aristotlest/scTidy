"""Recognition and unpacking of scTidy reference bundles (private).

A reference bundle is the ``sctidy_dict`` returned by ``read_reference``: a Mapping with a
``'reference'`` entry (an AnnData or ``sctidy_object``) plus optional ``'support'`` and
``'lodo'`` tables and any extra data declared in the folder manifest. A plain reference object
(AnnData or ``sctidy_object``) is not a Mapping and keeps working everywhere unchanged.
"""
from collections.abc import Mapping

from sctidy.core import _registry

#: Kind of the standard reference record written by ``read_reference`` / ``write_reference``.
REFERENCE_KIND = 'sctidy_reference_v1'
#: Kind of the pseudobulk maturity reference record written by ``build_maturity_reference``.
MATURITY_REFERENCE_KIND = 'sctidy_maturity_reference_v1'


def _is_reference_object(value):
    """True when ``value`` is an AnnData or sctidy_object (they have ``obs`` and ``var``)."""
    adata = _registry.as_adata(value)
    return adata is not None and hasattr(adata, 'obs') and hasattr(adata, 'var')


def is_reference_bundle(reference):
    """True when ``reference`` is a reference bundle: a Mapping holding a ``'reference'`` object."""
    return (isinstance(reference, Mapping) and 'reference' in reference
            and _is_reference_object(reference['reference']))


def unpack_reference(reference, *, support=None, lodo=None):
    """``(reference object, support, lodo)`` from an object or a reference bundle.

    A bundle supplies its ``'support'`` and ``'lodo'`` entries when the corresponding argument is
    ``None`` (explicit arguments win). A Mapping without a valid ``'reference'`` object raises
    ``ValueError``; any other value is returned unchanged.
    """
    if not isinstance(reference, Mapping):
        return reference, support, lodo
    if not is_reference_bundle(reference):
        raise ValueError('reference must be an AnnData/sctidy_object or a reference bundle returned '
                         'by read_reference (a mapping with a "reference" object)')
    if support is None:
        support = reference.get('support')
    if lodo is None:
        lodo = reference.get('lodo')
    return reference['reference'], support, lodo


def is_standard_reference(reference):
    """True when ``reference`` carries a standard pseudobulk reference record.

    Accepts the ``maturity_reference`` record of ``build_maturity_reference`` and the
    ``reference`` record of ``read_reference`` / ``write_reference``.
    """
    maturity = _registry.section(reference, _registry.MATURITY_REFERENCE)
    if isinstance(maturity, Mapping) and maturity.get('kind') == MATURITY_REFERENCE_KIND:
        return True
    record = _registry.section(reference, _registry.REFERENCE)
    return isinstance(record, Mapping) and record.get('kind') == REFERENCE_KIND
