# Reaction-diffusion solver for students

Small finite-difference solvers for reaction-diffusion systems in 1D and 2D, with an
interactive window: watch the solution evolve, perturb it with the mouse, move parameter
sliders, and look at the matrices of the scheme.

The code has two layers:

* **Numerical layer** -- the model files (`schnakenberg.py`, `gray_scott.py`, ...) and
  `matrices.py`. Everything mathematical is written out here: grid, Laplacian matrix,
  reaction terms, time-stepping scheme, initial condition. **This is the part you edit.**
* **Window** -- the `rdgui` folder. You never need to open it; a model file only calls
  `run(...)` at the end.

## Getting started

### 1. Install Python (3.9 or newer)

**Windows**

1. Go to <https://www.python.org/downloads/> and click *Download Python 3.x*.
2. Run the installer. On the first screen **tick "Add python.exe to PATH"**, then click
   *Install Now*.
3. Check: open *Command Prompt* (Start menu, type `cmd`) and type `py --version`.
   It should print `Python 3.x.y`.

**macOS**

1. Go to <https://www.python.org/downloads/>, download the macOS installer and run it.
2. Check: open *Terminal* (Cmd+Space, type `Terminal`) and type `python3 --version`.

**Linux** (Debian / Ubuntu; other distributions have similar packages)

Python is usually already there. Install the extra pieces with

```
sudo apt install python3 python3-pip python3-venv idle3 libxcb-cursor0
```

Below, **use the command for your system** wherever `python` appears:

| Windows | macOS | Linux |
|---|---|---|
| `py` | `python3` | `python3` (or `python` inside the virtual environment, see step 4) |

### 2. Unzip the folder

Unzip the downloaded `.zip` file anywhere, e.g. into *Documents* (Windows: right-click ->
*Extract All...*). You get a folder `rd_solver` containing this README.

### 3. Open a terminal in the folder

* **Windows**: open the `rd_solver` folder in File Explorer, click into the address bar,
  type `cmd` and press Enter.
* **macOS**: open *Terminal*, type `cd ` (with a space), drag the `rd_solver` folder into
  the Terminal window and press Enter.
* **Linux**: right-click the folder and choose *Open in Terminal*.

### 4. Install the packages (only once)

**Windows**

```
py -m pip install -r requirements.txt
```

**macOS**

```
python3 -m pip install -r requirements.txt
```

**Linux** -- the system Python does not allow `pip install`, so create a *virtual
environment* (a private copy of Python inside the folder) first:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

After that, every time you open a new terminal, run `source .venv/bin/activate` first;
inside it the command is simply `python`.

This installs NumPy, SciPy, pyqtgraph and PyQt6 (the window library).

### 5. Run a model

You can work with only a terminal, or with VS Code.

#### A. Terminal only

```
py fitzhugh_nagumo.py            (Windows)
python3 fitzhugh_nagumo.py       (macOS)
python fitzhugh_nagumo.py        (Linux, inside the virtual environment)
```

The window opens; press **Run** (or the space bar).

To change `CONFIG`, `DIM` or `SCHEME` you need an editor. The simplest one comes with
Python: **IDLE**.

* Windows: right-click the `.py` file -> *Edit with IDLE* (on Windows 11 first
  *Show more options*).
* macOS: open *IDLE* (Applications -> Python 3.x), then *File -> Open*.
* Linux: in the terminal with the virtual environment active, run
  `python -m idlelib fitzhugh_nagumo.py` (so that IDLE uses the Python with the packages).

In IDLE, edit, save (Ctrl+S) and press **F5** to run the file.

#### B. VS Code

1. Install VS Code from <https://code.visualstudio.com/>.
2. In VS Code open the *Extensions* view (Ctrl+Shift+X), search for **Python** (by
   Microsoft) and install it.
3. *File -> Open Folder...* and choose the `rd_solver` folder.
4. Choose the Python interpreter: Ctrl+Shift+P, type *Python: Select Interpreter*, and
   pick the Python you installed (on Linux: the one in `.venv`).
5. *Terminal -> New Terminal* opens a terminal already in the folder; install the packages
   there as in step 4 (skip this if you have done it already in a terminal).
6. Open a model file (e.g. `fitzhugh_nagumo.py`) and click the **Run Python File** button
   (the triangle in the top-right corner).

Do not use Shift+Enter or *Run in Interactive Window*: they send single lines to an
interactive console instead of running the whole file.

#### Other editors

* **PyCharm**: open the folder as a project, right-click the model file -> *Run*.
* **Anaconda / Spyder**: NumPy, SciPy and PyQt5 are already installed, so
  `pip install pyqtgraph` is enough. In Spyder the console already runs its own Qt
  window loop; if the window does not appear or closes at once, choose *Run ->
  Configuration per file -> Execute in an external system terminal*.

### Troubleshooting

* **`No module named 'pyqtgraph'`** (or `numpy`, `scipy`, `PyQt6`): the packages were
  installed for a different Python than the one running the file. Install them with
  `<python> -m pip install -r requirements.txt`, using exactly the command you use to run
  the file; in VS Code check that the selected interpreter is the same one.
* **Windows: typing `python` opens the Microsoft Store**: use `py` instead.
* **Linux: `externally-managed-environment`** when running pip: use the virtual
  environment from step 4.
* **Linux: `Could not load the Qt platform plugin "xcb"`**:
  `sudo apt install libxcb-cursor0`.
* **The solution blows up** (red message in the window): the scheme is unstable for this
  time step, e.g. explicit Euler with a large `dt`. Lower `dt` with the slider, or use
  `SCHEME = "imex"`.

## Choosing an example, dimension and scheme

Every model file starts with the same three switches:

```python
CONFIG = "spots"    # which example (list of choices in the comment below it)
DIM    = 2          # space dimension: 1 or 2
SCHEME = "imex"     # time-stepping scheme at the start (see below)
```

Change them, save, and run the file again. `CONFIG` is only the starting preset: in the
window every preset can also be chosen from the menu **Presets**. In the same way `SCHEME`
is only the starting scheme: the panel **Method** of the window switches it at any time.
Every file writes out three schemes itself (explicit Euler, IMEX, Crank-Nicolson, section 4)
and takes five more from `schemes.py` (RK4, ETDRK4 and the adaptive TR-BDF2, BDF2, ROS2; see
the last section). With `SCHEME = "euler"` the time step `dt` is set small enough for explicit
Euler automatically; press a higher speed button or move the diffusion sliders up and you can
watch it become unstable.

| File | Model | Presets (`CONFIG` choices) |
|---|---|---|
| `schnakenberg.py` | Schnakenberg (**template file**) | `spots`, `invasion` (rings from a bump in the centre break into spots) |
| `gierer_meinhardt.py` | Gierer-Meinhardt (+ saturation `kappa`) | `spots`, `stripes` |
| `gray_scott.py` | Gray-Scott | `spots` (dividing), `maze`, `coral`, `chaos` (moving wave fragments), `replicating` (self-replicating pulses in 1D) |
| `fitzhugh_nagumo.py` | FitzHugh-Nagumo | `pulse`, `spiral`, `spiral_pair`, `target` (pacemaker: rings from the centre), `oscillatory`, `turing`, `turing_spots` |
| `three_species.py` | cyclic competition, **3 components** | `random` (many spirals), `sectors` (one spiral in the centre) |

## How a model file is organised

```
1. Switches, grid  CONFIG, DIM, N, LENGTH, BC, SCHEME  ->  x = grid(...),  L = laplacian(...)
2. Parameters      configs = {...} (presets);  params = configs[CONFIG];  params["dt"] = ...
3. Reaction terms  reaction(U, p)
4. Schemes         build_xxx(p)  and  step_xxx(U, p, M)  for xxx = euler, imex, cn
5. Initial cond.   initial(p, config)
6. Window          schemes = {...} + make_schemes(...) from schemes.py;
                   run(step=..., build=..., initial=..., params=..., configs=configs, config=CONFIG,
                       reaction=reaction, names=[...], dim=DIM, length=LENGTH,
                       methods=schemes, method=SCHEME, speed_levels=SPEED_LEVELS)
```

* **State `U`**: a NumPy array of shape `(number of components, N**DIM)`.
  `u, v = U` gives the components; each is a vector with one value per grid point.
* **`build(p)`** returns a dict of matrices (and anything else the scheme needs, e.g.
  pre-factorised solvers). It is called at the start and again whenever a slider moves,
  because matrices like `I - dt*D*L` depend on the parameters. Every matrix in this dict
  appears in the *Matrices* tab.
* **`step(U, p, M)`** computes one time step and returns the new state.
* **`configs`** (presets): a dict `{name: dict(parameter=value, ...)}`. Every parameter
  gets a slider. The time step `dt` is not part of the presets; it is set after them,
  depending on the scheme.
* **`initial(p, config)`** returns the starting state of the preset called `config`; the
  window calls it at the start, when a preset is chosen and on *Reset*.
* **`reaction`** is passed to `run` so that the window can draw nullclines and find
  steady states (menu *View* and *Initial condition*).

### The grid and the vector of unknowns

Unknowns sit at cell centres `x_i = (i + 1/2) h`, `h = LENGTH / N`. In 2D the `N x N`
values are stored in **one** vector of length `N*N`, row after row (`k = i + N*j`), so the
Laplacian is an ordinary `N^2 x N^2` matrix:

```
L2 = kron(I, L1) + kron(L1, I)      # see laplacian_2d in matrices.py
```

Run `python matrices.py` to print small examples. In 2D, `X, Y = grid(2, N, LENGTH)` gives
the coordinates in the same order, so initial conditions are written directly, e.g.
`np.exp(-((X - 50)**2 + (Y - 50)**2))`. Boundary conditions (`"neumann"`, `"periodic"`,
`"dirichlet"`) change only the first and last rows of the 1D matrix (ghost cells, explained
at the top of `matrices.py`).

## Typical changes

**Change a nonlinearity** -- edit `reaction`:

```python
def reaction(U, p):
    u, v = U
    f = p["a"] - u + u**2 * v / (1 + p["K"] * u**2)   # new saturation term
    g = p["b"] - u**2 * v
    return np.array([f, g])
```

and add `K=0.1` to the dicts in `configs` (it gets a slider automatically). The phase
plane (menu *View*) shows the new nullclines at once.

**Try a new scheme** -- write a new pair `build_xxx(p)` / `step_xxx(U, p, M)` next to the
three in any model file, add it to the `schemes` dict and set `SCHEME = "xxx"` (it also
appears in the panel **Method**, next to the other schemes).
For example a semi-implicit scheme with the linear part `-u` treated implicitly:

```python
def build_xxx(p):
    A_u = (1 + p["dt"]) * I - p["dt"] * p["Du"] * L     # (I + dt I - dt Du L) u^{n+1}
    A_v = I - p["dt"] * p["Dv"] * L
    return {"A_u": A_u, "A_v": A_v,
            "solve_u": factorized(A_u.tocsc()), "solve_v": factorized(A_v.tocsc())}

def step_xxx(U, p, M):
    u, v = U
    u_new = M["solve_u"](u + p["dt"] * (p["a"] + u**2 * v))
    v_new = M["solve_v"](v + p["dt"] * (p["b"] - u**2 * v))
    return np.array([u_new, v_new])
```

**Add a component** -- see `three_species.py`: one more name in `names`, one more line in
`reaction`, in each `step_xxx` and in `initial`.

**New model** -- copy `schnakenberg.py` and edit it.

## The window

* **Menu Presets**: the presets of the model file (`configs`). Choosing one sets its
  parameters and restarts from its initial condition.
* **Menu Initial condition**: *From the preset* (the model file's `initial(p, config)`), or
  an initial condition built by the window: *steady state + noise*, *+ bump*, *+ cosine
  mode*, *two halves*. These open a small window with one row per component: a constant
  **value**, the amplitude of random **noise**, and the bump height / mode amplitude /
  right-half value. *Fill values with a steady state* solves `reaction = 0` for a
  homogeneous state starting from the values in the table (type another guess to find
  another steady state) and says whether it is stable for the ODE. *Apply* restarts the
  simulation; *Reset* always restarts from the current initial condition.
* **Menu View -> Phase plane and nullclines**: a second window with the plane of two
  components (choose them at the top), the nullclines `f_u = 0`, `f_v = 0`, arrows showing
  the direction of the reaction ODE, the homogeneous steady states (filled: stable for the
  ODE, open: unstable, with the eigenvalues of the Jacobian below the plot). The tick
  *Solution as points* (off at the start) adds the solution itself: every grid point x
  is drawn as one black dot at `(u(x), v(x))`, so the whole spatial pattern is seen in
  the phase plane (in 1D the dots are joined in the order of x); a short explanation
  appears below the plot. The window follows the simulation live. Each axis has
  *Auto / min / max* as in the main window: *Auto* follows the solution, otherwise type
  the range (zooming or dragging with the mouse also switches *Auto* off). With more than two components the others are fixed at their
  spatial mean.
* **Simulation**: Run / Pause (space bar), Step (one time step), Reset (restarts from the
  current initial condition), steps per frame.
* **Brush**: click or drag on any field, also while the simulation runs.
  Left button paints `+strength`, right button `-strength`. *Set* mode pulls the values
  towards `strength` (in 1D towards the mouse height, so you can draw a profile).
  *Apply to: All fields* perturbs every component at once. The dashed circle shows the
  brush size.
* **Parameters**: slider + box for each entry of `params`; values outside the slider range
  can be typed in the box. *Restore defaults* resets them to the values of the preset.
* **Display**: colour map (2D); for every component the y-range (1D) or colour scale (2D):
  *Auto* follows the solution, otherwise type *min* and *max* (in 2D dragging the ends of
  the colour bar does the same); and *Smooth display*: colours
  interpolated between grid points in 2D, a smooth monotone curve through the grid
  values in 1D. Only the picture is smoothed, never the data.
* **Files**: *Save image* (PNG of the fields), *Save state* / *Load state* (`.npz`; in
  Python: `np.load("file.npz")["U"]`).
* Tabs: **Time series** (mean, L2 norm, max-min, ... of every component),
  **Kymograph** (x-t picture; in 2D along the middle row), **Matrices** (every matrix
  returned by `build`, with its values, symmetry, diagonal and the top-left block).

If the solution becomes NaN or infinite (e.g. explicit Euler with too large `dt`), the
simulation stops, the last finite state is restored and a red message explains what
happened. Errors in your code (e.g. a wrong key in `p`) are shown the same way, with the
full traceback in the console.

The time steps are computed in a separate thread, in parallel with the drawing, so the
mouse and the buttons keep working while the simulation runs. Mouse perturbations and
slider changes are applied between two time steps. (One consequence: do not open
matplotlib windows from inside `step` or `build`; `print` is fine.)

`run(...)` returns the final state when the window is closed:
`U_final = run(...)`.

## More schemes and an adaptive time step (`schemes.py`)

`schemes.py` contains eight time-stepping schemes for any model of the form
`U_t = D L U + reaction(U)`, each written out step by step:

| scheme | time step | order |
|---|---|---|
| `euler`, `imex`, `crank-nicolson` | fixed `dt` | 1 |
| `rk4`, `etdrk4` (diffusion solved exactly with a fast transform) | fixed `dt` | 4 |
| `tr-bdf2` (fully implicit, Newton), `bdf2` (variable step), `ros2` (Rosenbrock) | adaptive, at most `dt_max` | 2 |

Every model file and the notebook **`FHN_methods.ipynb`** use all of them (section 6 of a
model file):

```python
from schemes import make_schemes

def diffusion(p):                                    # diffusion coefficient of every component
    return [p["Du"], p["Dv"]]

for name, pair in make_schemes(reaction, L, diffusion, bc=BC, N=N, dim=DIM, h=h).items():
    schemes.setdefault(name, pair)                   # the file's own euler / imex / crank-nicolson stay
params["rtol"], params["atol"] = 1e-4, 1e-6          # tolerances of the adaptive schemes
run(step=step, build=build, ..., methods=schemes, method=SCHEME,
    speed_levels=[1e-3, 1e-1, 1e1, 1e3, 1e5])
```

A new model needs only its own `diffusion(p)`: e.g. `three_species.py` returns
`[p["D"], p["D"], p["D"]]`.

With `methods=...` the window gets a panel **Method**: the scheme (it can be changed while the
simulation runs; the state is kept), the speed buttons **1, 2, 3, ...** from `speed_levels` (they set
`dt`, or `dt_max` of an adaptive scheme), `rtol`, `atol`, and the last step size with the number of
rejected steps and Newton iterations; `dt`, `rtol` and `atol` then have no slider in
*Parameters*. A tab **Time step** shows `dt(t)`. Without `methods=...` the window is as before.

An adaptive `step(U, p, M)` returns `(U_new, info)` with `info["dt"]` = the step actually taken; the
window adds it to `t`. Large steps are allowed: a scheme with an explicit part may blow up (the window
stops and restores the last good state), an adaptive scheme takes smaller steps instead.

Tests: `python tests/test_schemes.py` (orders of convergence, adaptivity, all presets) and
`python tests/test_simulator.py`.
