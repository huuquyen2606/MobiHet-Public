"""MobiHet DT ablations (methods/mobihet_dtabl.py) on a mixed-model case: methods.mobihet_mixed with every backbone group
built as DTAblation + mobihet_gen.Method + BackboneGroup instead of BackboneGroup.
Lockstep, assignment, evaluation and state unchanged."""
from methods import mobihet_gen as G
from methods import mobihet_mixed as M
from methods.mobihet_dtabl import DTAblation


class GroupArm(DTAblation, G.Method, M.BackboneGroup):
    pass


class Method(M.Method):
    def __init__(self, env, assignment, models):
        group = M.BackboneGroup                                                # M.Method builds its groups by this module name
        M.BackboneGroup = GroupArm
        try:
            super().__init__(env, assignment, models)
        finally:
            M.BackboneGroup = group
