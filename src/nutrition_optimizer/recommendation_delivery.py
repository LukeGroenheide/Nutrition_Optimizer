"""Evidence required to retry an immutable recommendation handoff."""


class RecommendationNotAcceptedError(RuntimeError):
    """A sender certifies that it did not accept this message for delivery.

    Generic HTTP errors/timeouts do not establish this fact. The current
    BlueBubbles adapter deliberately never raises this exception.
    """


def definitely_not_accepted(exc: BaseException) -> bool:
    return isinstance(exc, RecommendationNotAcceptedError)
