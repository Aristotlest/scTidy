"""Exception hierarchy for the unified resource layer.

All resource-layer failures derive from :class:`ResourceError`, so a caller can
catch the whole family with a single ``except`` clause while still being able to
distinguish the specific causes (missing file, license gate, checksum mismatch,
offline mode).
"""


class ResourceError(Exception):
    """Base class for every error raised by :mod:`sctidy.resources`."""


class ResourceNotFoundError(ResourceError):
    """A resource could not be located locally and no download was allowed.

    The message carries a ready-to-paste ``fetch_resource(...)`` call so the
    user can download the resource explicitly.
    """


class ResourceLicenseError(ResourceError):
    """Downloading was refused because the resource is license-gated.

    Resources whose ``license_status`` is not ``'verified'`` or whose
    ``auto_fetch`` is ``False`` are never fetched over the network; the user
    must supply a local file instead.
    """


class ResourceChecksumError(ResourceError):
    """A downloaded or local file did not match its expected checksum/size."""


class OfflineError(ResourceError):
    """A network access was attempted while ``SCTIDY_OFFLINE`` is set."""
