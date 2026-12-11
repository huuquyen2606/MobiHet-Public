"""MobiHet DT ablations (methods/mobihet_dtabl.py) on a mixed-model case: methods.mobihet_mixed_l4 with every backbone group
built as DTAblation + mobihet_gen.Method + GroupL4 instead of GroupL4.
Lockstep, assignment, evaluation and state unchanged."""
from methods import mobihet_gen as G
from methods import mobihet_mixed_l4 as M
from methods.mobihet_dtabl import DTAblation


class GroupArm(DTAblation, G.Method, M.GroupL4):
    pass


class Method(M.Method):
    def __init__(self, env, assignment, models):
        group = M.GroupL4                                                # M.Method builds its groups by this module name
        M.GroupL4 = GroupArm
        try:
            super().__init__(env, assignment, models)
        finally:
            M.GroupL4 = group
