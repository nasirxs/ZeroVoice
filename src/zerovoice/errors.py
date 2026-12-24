"""Zero Voice error types. Messages are written for end users: what went wrong and what to do."""


class ZVError(Exception):
    """Base class for expected, user-actionable errors."""

    exit_code = 1


class ReferenceAudioError(ZVError):
    exit_code = 2


class ModelNotFoundError(ZVError):
    exit_code = 3


class GPUUnavailableError(ZVError):
    exit_code = 4


class GenerationError(ZVError):
    exit_code = 5
