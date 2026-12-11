"""MobiHet L4 ablations on a mixed-model case: methods.mobihet_mixed with every backbone group built as
Ablation + BackboneGroup (methods/mobihet_ablation.py) instead of BackboneGroup. Lockstep, assignment, evaluation and state unchanged."""
from methods import mobihet_mixed as M
from methods.mobihet_ablation import Ablation


class GroupAblation(Ablation, M.BackboneGroup):
    pass


class Method(M.Method):
    def __init__(self, env, assignment, models):
        group = M.BackboneGroup                                                # M.Method builds its groups by this module name
        M.BackboneGroup = GroupAblation
        try:
            super().__init__(env, assignment, models)
        finally:
            M.BackboneGroup = group
