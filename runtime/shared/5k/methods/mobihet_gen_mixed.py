"""MobiHet with a GEN generator arm (methods/mobihet_gen.py; owner 02/12/2026: MobiHet DT = main method) on a mixed-model
case: methods.mobihet_mixed with every backbone group built as mobihet_gen.Method + BackboneGroup instead of BackboneGroup.
Lockstep, assignment, evaluation and state unchanged; every gen knob off = mobihet_mixed bit-exact."""
from methods import mobihet_gen as G
from methods import mobihet_mixed as M


class GroupGen(G.Method, M.BackboneGroup):
    pass


class Method(M.Method):
    def __init__(self, env, assignment, models):
        group = M.BackboneGroup                                                # M.Method builds its groups by this module name
        M.BackboneGroup = GroupGen
        try:
            super().__init__(env, assignment, models)
        finally:
            M.BackboneGroup = group
