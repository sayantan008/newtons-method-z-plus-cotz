import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings

warnings.filterwarnings('ignore')

width, height = 7680, 4320
export_dpi = 1200

x_min, x_max = -np.pi*2.5, np.pi*2.5
y_min, y_max = -np.pi*1.40625, np.pi*1.40625

max_iter = 50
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

    newly_converged = np.zeros(Z.shape, dtype=bool)
    newly_converged[active] = converged

    iterations[newly_converged] = i
    roots[newly_converged] = Z[newly_converged]

    active[active] = ~converged

print("Coloring...")
root_indices = np.round((roots.real - np.pi/2) / np.pi)

hue = np.mod(root_indices, 6) / 6.0

shading = 1.0 - np.log(iterations + 1) / np.log(max_iter + 1)

hsv_img = np.zeros((height, width, 3))
hsv_img[..., 0] = hue
hsv_img[..., 1] = 0.85
hsv_img[..., 2] = shading

rgb_img = mcolors.hsv_to_rgb(hsv_img)

print("Rendering...")
fig, ax = plt.subplots(figsize=(16, 9), dpi=300)

ax.imshow(rgb_img,
          extent=[x_min, x_max, y_min, y_max],
          interpolation='bicubic',
          origin='lower')

ax.set_xlabel("Re(z)", fontsize=14)
ax.set_ylabel("Im(z)", fontsize=14)
ax.set_title("Newton Fractal for sin(z): z + cot(z)", fontsize=16)

xticks = np.array([-2*np.pi, -np.pi, 0, np.pi, 2*np.pi])
ax.set_xticks(xticks)
ax.set_xticklabels([r"$-2\pi$", r"$-\pi$", r"$0$", r"$\pi$", r"$2\pi$"])

yticks = np.array([-np.pi, 0, np.pi])
ax.set_yticks(yticks)
ax.set_yticklabels([r"$-\pi$", r"$0$", r"$\pi$"])

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08)

file_name = "z+cotz_roots_full_plane.png"
plt.savefig(file_name, dpi=export_dpi, bbox_inches='tight', pad_inches=0)
print(f"Saved: {file_name} at {export_dpi} DPI")
