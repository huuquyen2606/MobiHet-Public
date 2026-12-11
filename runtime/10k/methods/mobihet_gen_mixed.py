"""MobiHet with a GEN generator arm (methods/mobihet_gen.py; owner 02/12/2026: MobiHet DT = main method) on a mixed-model
case: methods.mobihet_mixed_l4 with every backbone group built as mobihet_gen.Method + GroupL4 instead of GroupL4.
Lockstep, assignment, evaluation and state unchanged; every gen knob off = mobihet_mixed_l4 bit-exact."""
from methods import mobihet_gen as G
from methods import mobihet_mixed_l4 as M


class GroupGen(G.Method, M.GroupL4):
    pass


class Method(M.Method):
    def __init__(self, env, assignment, models):
        group = M.GroupL4                                                # M.Method builds its groups by this module name
        M.GroupL4 = GroupGen
        try:
            super().__init__(env, assignment, models)
        finally:
            M.GroupL4 = group
