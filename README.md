# Newton Iteration Plotting: z + cot z

Python code for the Newton-iteration plots of `N(z) = z + cot z` in the complex plane, used in the figures of the accompanying paper.

Newton's method `z − f(z)/f'(z)` applied to `f(z) = cos z` gives `z − cos z / (−sin z) = z + cot z`. Since `tan(w + π/2) = −cot w`, the substitution `z = w + π/2` turns the Newton map for `sin z`, `z − tan z`, into `w + cot w`, so both functions lead to the same dynamics, shifted by `π/2`. The poles of `tan z` are at `π/2 + kπ` and those of `cot z` at `kπ`, so the zooms here are centred at the pole `z = 0`.

Each script builds a grid of starting points `z = x + iy`, applies the Newton map until the step size falls below a tolerance, and records for every point how many iterations it needed and, where used, which fixed point it reached. The scripts use two colouring algorithms.

## Algorithms

**Root convergence algorithm** (`*_roots_*`): each point is coloured by the root it converges to. The fixed points of `z + cot z` are `π/2 + kπ`, and the index `k` picks one of six hues. Brightness is `1 − log(n + 1) / log(max_iter + 1)` for iteration count `n`, so each basin is brightest near its root and darkens toward the basin boundary.

**Escape time algorithm** (`*_escape_*`): each point is coloured only by the number of iterations it takes to converge, regardless of which root it reaches. The count is log-scaled and normalised, mapped to a red ramp, and the gradient magnitude of the count (`scipy.ndimage.gaussian_gradient_magnitude`) is added as a bright overlay, which outlines the Julia set.

## Scripts

| Script | Algorithm | Region | Output figure |
|---|---|---|---|
| `scripts/z+cotz_roots_full_plane.py` | root convergence | `[−2.5π, 2.5π] × [−1.40625π, 1.40625π]` | `z+cotz_roots_full_plane.png` |
| `scripts/z+cotz_roots_zoom.py` | root convergence | zoom around `z = 0`, half-width 0.5 | `z+cotz_roots_zoom.png` |
| `scripts/z+cotz_escape_full_plane.py` | escape time | `[−2.5π, 2.5π] × [−1.40625π, 1.40625π]` | `z+cotz_escape_full_plane.png` |
| `scripts/z+cotz_escape_zoom.py` | escape time | zoom around `z = 0`, half-width 0.35 | `z+cotz_escape_zoom.png` |

The figures produced by the scripts are in [`figures/`](figures/).

## Figures

### Root convergence, full plane

![Root convergence, full plane](zcotz_roots_full_plane.png)

### Root convergence, zoom at z = 0

![Root convergence, zoom](zcotz_roots_zoom.png)

### Escape time, full plane

![Escape time, full plane](zcotz_escape_full_plane.png)

### Escape time, zoom at z = 0

![Escape time, zoom](zcotz_escape_zoom.png)

## Requirements

Python 3.8 or newer, with NumPy, Matplotlib and SciPy:

```bash
pip install -r requirements.txt
```

## Usage

Run any script from the folder where you want the image saved:

```bash
python scripts/z+cotz_roots_full_plane.py
```

Each script saves a PNG in the current folder.

| Script | Grid | Save dpi |
|---|---|---|
| `z+cotz_roots_full_plane.py` | 7680 × 4320 | 1200 |
| `z+cotz_roots_zoom.py` | 15360 × 8640 | 1200 |
| `z+cotz_escape_full_plane.py` | 15000 × 8000 | 600 |
| `z+cotz_escape_zoom.py` | 15000 × 8000 | 1200 |

### Memory and run time

These grids are large and need many gigabytes of RAM. For a quick preview, lower `width, height` near the top of a script (for example to `1920, 1080`) and reduce the dpi passed to `plt.savefig`. To look at a different region in the zoom scripts, change `center_x`, `center_y` and `zoom`.

## Author

Sayantan Chakraborty
