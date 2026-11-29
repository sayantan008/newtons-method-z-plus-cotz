import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_gradient_magnitude

width, height = 15000, 8000
x_min, x_max = -np.pi*2.5, np.pi*2.5
y_min, y_max = -np.pi*1.40625, np.pi*1.40625

max_iter = 100
tol = 1e-4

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

contrast = iter_norm**0.7

rgb_img = np.zeros((height, width, 3))

rgb_img[..., 0] = contrast
rgb_img[..., 1] = 0.05 * contrast
rgb_img[..., 2] = 0.05 * contrast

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
ax.set_title("Newton for cosz: z + cot(z)", fontsize=16)

xticks = np.array([-2*np.pi, -np.pi, 0, np.pi, 2*np.pi])
ax.set_xticks(xticks)
ax.set_xticklabels([r"$-2\pi$", r"$-\pi$", r"$0$", r"$\pi$", r"$2\pi$"])

yticks = np.array([-np.pi, 0, np.pi])
ax.set_yticks(yticks)
ax.set_yticklabels([r"$-\pi$", r"$0$", r"$\pi$"])

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08)

plt.savefig("z+cotz_escape_full_plane.png", dpi=600)
plt.show()
