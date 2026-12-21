"""Training recipes of the zoo on physioex's C5 ``Recipe`` engine (``Trainer.fit``).

=========  ============================================  ==============================
stage      recipe                                        model
=========  ============================================  ==============================
S1         :class:`~physioex_zoo.recipes.s1.S1Recipe`    one ``ZooChannel`` branch
S2         :class:`~physioex_zoo.recipes.s2.S2Recipe`    ``MultiChannelNet``, branches frozen
S3         :class:`~physioex_zoo.recipes.s3.S3Recipe`    ``MultiChannelNet``, fine-tuning
WN         :class:`~physioex_zoo.recipes.wholenight.WholeNightRecipe`  ``WholeNightNet``
=========  ============================================  ==============================

Mapping of the original loop options to ``Trainer.fit``: ``--patience/--min-vals`` ->
``patience/min_vals``; ``--val-every`` -> ``val_every``; ``--select`` -> ``select``;
``--minutes`` -> ``max_minutes``; ``--suspend-minutes`` -> ``suspend_minutes``; ``--resume`` ->
``resume``; the hourly ``last.pt`` -> ``checkpoint_every_minutes=60``; the starting checkpoint
competing for ``best.pt`` (S3) -> ``validate_at_start=True, start_competes=True``; the
non-finite gradient skip -> ``nonfinite="skip"``.
"""

from physioex_zoo.recipes.common import constant, cosine, warmup_cosine, warmup_cosine_fraction
from physioex_zoo.recipes.s1 import PROTOCOLS, S1Recipe
from physioex_zoo.recipes.s2 import STAGE_LR, MultimodalRecipe, S2Recipe
from physioex_zoo.recipes.s3 import S3Recipe
from physioex_zoo.recipes.wholenight import WholeNightRecipe

__all__ = [
    "PROTOCOLS",
    "STAGE_LR",
    "MultimodalRecipe",
    "S1Recipe",
    "S2Recipe",
    "S3Recipe",
    "WholeNightRecipe",
    "constant",
    "cosine",
    "warmup_cosine",
    "warmup_cosine_fraction",
]
