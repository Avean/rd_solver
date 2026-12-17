"""
rdgui -- interactive window for the reaction-diffusion solvers.

Students only need one line:

    from rdgui import run

and, at the end of their model file,

    run(step=step, build=build, initial=initial, params=params, names=[...], dim=DIM, length=LENGTH)

Everything else (plots, mouse painting, sliders, diagnostics) lives in this
package and does not have to be read.
"""
from .app import run

__all__ = ["run"]
