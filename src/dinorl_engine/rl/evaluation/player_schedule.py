"""Immutable schedule for player checkpoint evaluations."""


def due_checkpoint_units(
    *, base: int, validated: int, reserved: int, recorded: set[int]
) -> tuple[int, ...]:
    """Return missing initial, five-unit and final checkpoints in chronological order."""
    if (
        any(type(value) is not int for value in (base, validated, reserved))
        or base < 0
        or reserved <= 0
        or not 0 <= validated <= reserved
        or any(type(unit) is not int or unit < base or unit > base + reserved for unit in recorded)
    ):
        raise ValueError("invalid checkpoint schedule")
    last = base + validated
    candidates = {base, *(unit for unit in range(base + 1, last + 1) if unit % 5 == 0)}
    if validated == reserved:
        candidates.add(last)
    return tuple(sorted(candidates - recorded))
