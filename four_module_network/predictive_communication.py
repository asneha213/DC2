"""Compatibility alias for the canonical :mod:`tdas` implementation.

New code should import ``tdas``. Aliasing the module (rather than copying its
exports) preserves mutable runtime state such as DEVICE for older callers.
"""

import sys

if __name__ == "__main__":
    import runpy

    runpy.run_module("four_module_network.tdas", run_name="__main__")
else:
    from four_module_network import tdas

    sys.modules[__name__] = tdas
