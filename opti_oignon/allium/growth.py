#!/usr/bin/env python3
"""How a being grows, read from its genome: the rules of its bulb, hat, leaves, beard and moustache.

A gene sets no shape: it sets one rule of growth, somewhere between a floor and a ceiling this table holds, and the
shape is what comes of all of them. Whatever a genome says, mutated or cut short, a rule stays within its bounds; a gene
that was lost leaves its rule in the middle.

Integers only: a rule is counted in thousandths of its unit. Pure: no clock, no draw, nothing read.
"""

# Every new module hardcodes this; it is never overridable.
checkpoint_before_apply = True

ONE = 65535
# part -> rule -> (the SHAPE trait that sets it, its floor, its ceiling), in thousandths.
RULES = {
    "beard": {
        "roots": (26, 8000, 15000),     # how many locks of hair
        "long": (27, 32000, 74000),     # the longest, in drawn pixels
        "sides": (28, -350, 750),       # below 0 the sides outgrow the middle, above the middle outgrows them
        "locks": (29, 600, 4400),       # how many bundles they gather in
        "gather": (30, 0, 1000),        # how strongly
        "spread": (31, 750, 1300),      # how wide it opens under the cheeks
        "stiff": (32, 50, 300),         # how fast a root turns toward where it leans
        "sway": (33, 0, 1000),          # the waves the whole beard shares
        "waves": (34, 1200, 3400),      # how many of them
        "twist": (35, 0, 1000),         # how much the bundles turn around each other
        "even": (36, 20, 300),          # how unequal two neighbours are
        "thick": (37, 850, 1350),       # a root's width
        "supple": (38, 350, 1000),      # how much what hangs gives way
        "lean": (39, -1000, 1000),      # to which side it first gives
    },
    "bulb": {
        "belly": (40, 360, 540),        # how low it is widest
        "shoulder": (41, 1700, 3200),   # how full above
        "foot": (42, 1450, 2500),       # how full below
        "tilt": (43, -1000, 1000),
    },
    "hat": {
        "cover": (44, 700, 860),        # how much of the bulb's width it takes
        "taper": (45, 780, 1350),
        "side": (46, 0, 1000),          # how far it leans, to the side the being turns to
        "wobble": (47, -1000, 1000),
        "folds": (48, 4000, 8000),
    },
    "leaves": {
        "count": (49, 1600, 4400),
        "reach": (50, 750, 1250),
        "arch": (51, -300, 1000),
    },
    "moustache": {
        "curl": (23, -1000, 1000),      # its ends go down, or up
        "reach": (24, 9000, 19000),
        "body": (25, 2600, 5400),
    },
}
# The body's own genes set these: (trait, the value read as the floor, the one read as the ceiling, floor, ceiling).
FROM_BODY = {
    "bulb": {"wide": (0, 23552, 41984, 27000, 44000), "tall": (1, 15360, 41984, 68000, 94000),
             "veins": (4, 5, 12, 6000, 11000)},
    "hat": {"tall": (3, 23552, 50176, 58000, 92000), "limp": (5, 41984, 15360, 50, 1000)},
}
# Above this much twist, the bundles pass over each other: a rope of two, a plait of three, a flat one of four.
PLAITS = 830


def _between(value, first, last, floor, ceiling):
    """``value`` placed between two bounds, as it lies between ``first`` and ``last``; never past either.

    ``None``, a gene that was lost, reads as the middle.
    """
    if value is None:
        return (floor + ceiling) // 2
    if first > last:
        value, first, last = first + last - value, last, first
    value = max(first, min(last, value))
    return floor + (ceiling - floor) * (value - first) // (last - first)


def rules(shape):
    """Every rule of a being, by part, from its compiled SHAPE values ``{trait: value}``."""
    out = {part: {name: _between(shape.get(trait), 0, ONE, floor, ceiling)
                  for name, (trait, floor, ceiling) in held.items()} for part, held in RULES.items()}
    for part, held in FROM_BODY.items():
        for name, (trait, first, last, floor, ceiling) in held.items():
            out[part][name] = _between(shape.get(trait), first, last, floor, ceiling)
    return out


def bundles(beard):
    """How many bundles a beard gathers in: 1 to 4."""
    return max(1, min(4, (beard["locks"] + 500) // 1000))


def plaited(beard):
    """Whether its bundles pass over each other."""
    return beard["twist"] > PLAITS and bundles(beard) > 1
