"""Compatibility alias for the canonical :mod:`dc2` implementation.

New code should import ``dc2``. Aliasing the module (rather than copying its
exports) preserves mutable runtime state such as DEVICE for older callers.
"""

import sys

if __name__ == "__main__":
    import runpy

    runpy.run_module("four_module_network.dc2", run_name="__main__")
else:
    from four_module_network import dc2

    sys.modules[__name__] = dc2
