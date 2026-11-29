import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_gradient_magnitude

center_x = 0.0
center_y = 0.0

zoom = 0.35

width, height = 15000, 8000
dpi = 1200

aspect = height / width

x_min = center_x - zoom
x_max = center_x + zoom
y_min = center_y - zoom * aspect
y_max = center_y + zoom * aspect

max_iter = 120
tol = 1e-6

x = np.linspace(x_min, x_max, width)
y = np.linspace(y_min, y_max, height)
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

iterations = np.full(Z.shape, max_iter, dtype=np.float64)
active = np.ones(Z.shape, dtype=bool)

for i in range(max_iter):
    step = 1 / np.tan(Z[active] + 1e-12)
    Z[active] = Z[active] + step

    converged = np.abs(step) < tol

    temp = np.zeros(Z.shape, dtype=bool)
    temp[active] = converged

    iterations[temp] = i
    active[active] = ~converged

iter_log = np.log(iterations + 1)
iter_norm = (iter_log - iter_log.min()) / (iter_log.max() - iter_log.min())

edges = gaussian_gradient_magnitude(iter_norm, sigma=1.0)
edges = edges / edges.max()

contrast = iter_norm**0.85

rgb_img = np.zeros((height, width, 3))

rgb_img[..., 0] = contrast
rgb_img[..., 1] = 0.15 * contrast
rgb_img[..., 2] = 0.1 * contrast

rgb_img += edges[..., None] * 1.5

rgb_img = np.clip(rgb_img, 0, 1)

fig, ax = plt.subplots(figsize=(16, 9))

ax.imshow(rgb_img,
          extent=[x_min, x_max, y_min, y_max],
          origin='lower',
          interpolation='bicubic',
          aspect='auto')

ax.set_xlabel("Re(z)", fontsize=14)
ax.set_ylabel("Im(z)", fontsize=14)
ax.set_title("Zoomed: Newton of cosz: z + cot(z)", fontsize=16)

ax.set_xticks(np.linspace(x_min, x_max, 5))
ax.set_yticks(np.linspace(y_min, y_max, 5))

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08)

plt.savefig("z+cotz_escape_zoom.png", dpi=dpi)
plt.show()
