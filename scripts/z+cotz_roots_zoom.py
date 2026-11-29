import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

width, height = 15360, 8640
export_dpi = 1200

center_x = 0.0
center_y = 0.0
zoom = 0.5

aspect = height / width

x_min = center_x - zoom
x_max = center_x + zoom
y_min = center_y - zoom * aspect
y_max = center_y + zoom * aspect

max_iter = 100
tol = 1e-4

print(f"Allocating grid {width}x{height}...")

x = np.linspace(x_min, x_max, width)
y = np.linspace(y_min, y_max, height)
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

iterations = np.full(Z.shape, max_iter, dtype=np.float64)
roots = np.zeros_like(Z)
active = np.ones(Z.shape, dtype=bool)

print("Computing Newton (z = z + cot(z))...")

for i in range(max_iter):
    step = 1 / np.tan(Z[active] + 1e-12)
    Z[active] = Z[active] + step

    converged = np.abs(step) < tol

    mask = np.zeros(Z.shape, dtype=bool)
    mask[active] = converged

    iterations[mask] = i
    roots[mask] = Z[mask]

    active[active] = ~converged

root_indices = np.round((roots.real - np.pi/2) / np.pi)

hue = np.mod(root_indices, 6) / 6.0

shading = 1.0 - np.log(iterations + 1) / np.log(max_iter + 1)

hsv_img = np.zeros((height, width, 3))
hsv_img[..., 0] = hue
hsv_img[..., 1] = 0.85
hsv_img[..., 2] = shading

rgb_img = mcolors.hsv_to_rgb(hsv_img)

fig, ax = plt.subplots(figsize=(16, 9), dpi=400)

ax.imshow(rgb_img,
          extent=[x_min, x_max, y_min, y_max],
          interpolation='bicubic',
          origin='lower')

ax.set_xlabel("Re(z)", fontsize=14)
ax.set_ylabel("Im(z)", fontsize=14)
ax.set_title("Newton Fractal (z + cot(z), cos z)", fontsize=16)

ax.set_xticks(np.linspace(x_min, x_max, 5))
ax.set_yticks(np.linspace(y_min, y_max, 5))

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08)

file_name = "z+cotz_roots_zoom.png"

plt.savefig(file_name,
            dpi=export_dpi,
            bbox_inches='tight',
            pad_inches=0)

print(f"Saved: {file_name}")
