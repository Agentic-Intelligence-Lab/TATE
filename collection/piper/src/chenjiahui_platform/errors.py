class PlatformError(Exception):
    """Base class for expected platform errors."""


class BoundaryError(PlatformError):
    """A path or identifier would escape the workspace boundary."""


class ConfigError(PlatformError):
    """A project or profile configuration is invalid."""


class RegistryError(PlatformError):
    """A project or profile cannot be resolved safely."""
