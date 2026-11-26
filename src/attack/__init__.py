"""Attack-side code: preflight gates (step 4) and the paper-path parts of the reconstructor (step 6).

`inversefed` is imported first on purpose. inversefed/__init__ imports inversefed.reconstruction_algorithms,
which builds its classes from the mixins in this package, and the mixin modules import inversefed submodules.
Importing the package here makes `import src.attack.<module>` safe as a FIRST import (tests): inversefed is fully
initialised before any mixin module runs. In the run loop `inversefed` is imported earlier, so this is a no-op.
"""
import inversefed  # noqa: F401  (import-order guard, see docstring)
