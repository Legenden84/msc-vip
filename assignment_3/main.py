import os
import sys
import random
import warnings
import matplotlib

matplotlib.use("Agg")  # no windows: every figure is saved, so plt.show() below does nothing
warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
sys.path.insert(0, "data")  # ps_utils.py and the .mat files are in data/

# source: beethoven_run.py
import numpy as np
import ps_utils
import numpy.linalg as la
import matplotlib.pyplot as plt


def save(name, close=True):
    """Save the current figure as figures/<name>.png and add it to the mosaic."""
    os.makedirs(os.path.dirname("figures/" + name), exist_ok=True)
    plt.savefig("figures/" + name + ".png", dpi=100, bbox_inches="tight")
    if close:
        plt.close()
    saved.append("figures/" + name + ".png")


def save_depth(name, title):
    """Save the surface from ps_utils.display_surface() from two viewpoints."""
    plt.title("Depth, " + title)
    save(name + "_depth", close=False)
    plt.gca().view_init(elev=60, azim=120)  # second viewpoint, seen from above
    save(name + "_depth_top")


def mosaic(title, files, path):
    # AI declaration: helper that puts all saved PNGs of one task in a grid
    rows = (len(files) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(13, 2.4 * rows), squeeze=False)
    for ax, f in zip(axes.flat, files + [None] * (4 * rows - len(files))):
        ax.axis("off")
        if f is not None:
            ax.imshow(plt.imread(f))
    fig.suptitle(title)
    fig.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


tasks = []  # (title, saved PNGs) for each task's mosaic


# ===========================================================================
# Task 5: shiny_vase2
# ===========================================================================
print("Task 5: shiny_vase2")
random.seed(0)
saved = []

# source: ps_utils.py
I, mask, S = ps_utils.read_data_file('data/shiny_vase2')

# source: beethoven_run.py
nz = np.where(mask > 0)
m,n = mask.shape

# for each mask pixel, collect image data (22 images instead of 3)
J = np.zeros((22, len(nz[0])))
for i in range(22):
    # source: beethoven_run.py
    Ii = I[:,:,i]
    J[i,:] = Ii[nz]

# solve for M = rho*N (S is 22 x 3: pseudo-inverse instead of la.inv)
iS = la.pinv(S)
# source: beethoven_run.py
M = np.dot(iS, J)

M_woodham = M

# RANSAC instead of the pseudo-inverse, one pixel at a time (threshold <= 2.0)
# Woodham is the fallback
M = M_woodham.copy()
for p in range(len(nz[0])):
    # source: ps_utils.py
    res = ps_utils.ransac_3dvector((J[:,p], S), 2.0, verbose=0)
    if res is not None and np.any(res[0]):
        M[:,p] = res[0]
M_ransac = M

for name, title, M in [("woodham", "Woodham (pseudo-inverse)", M_woodham), ("ransac", "RANSAC (threshold 2.0)", M_ransac)]:
    # source: beethoven_run.py
    Rho = la.norm(M, axis=0)
    N = M/np.tile(Rho, (3,1))

    # source: beethoven_run.py
    n1 = np.zeros((m,n))
    n2 = np.zeros((m,n))
    n3 = np.ones((m,n))
    n1[nz] = N[0,:]
    n2[nz] = N[1,:]
    n3[nz] = N[2,:]

    # albedo as a 2D image, filled in like n1
    albedo = np.zeros((m,n))
    albedo[nz] = Rho
    plt.imshow(albedo, cmap="gray")
    plt.title("Albedo, " + title)
    save("task_5/" + name + "_albedo")

    # source: beethoven_run.py
    _,(ax1,ax2,ax3) = plt.subplots(1,3)
    ax1.imshow(n1)
    ax2.imshow(n2)
    ax3.imshow(n3)
    plt.show()

    plt.suptitle("Normals, " + title)
    save("task_5/" + name + "_normals")

    # source: beethoven_run.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)

    # source: beethoven_run.py
    ps_utils.display_surface(z)

    save_depth("task_5/" + name, title)

# smooth the RANSAC normal field (n1, n2, n3)
r1, r2, r3 = n1, n2, n3
for iters in [10, 50, 200]:
    # source: ps_utils.py
    n1, n2, n3 = ps_utils.smooth_normal_field(r1, r2, r3, mask, iters=iters)
    title = "RANSAC + smoothing (%d iters)" % iters
    saved.append(None)  # no albedo: smoothing only changes the normals

    # source: beethoven_run.py
    _,(ax1,ax2,ax3) = plt.subplots(1,3)
    ax1.imshow(n1)
    ax2.imshow(n2)
    ax3.imshow(n3)
    plt.show()

    plt.suptitle("Normals, " + title)
    save("task_5/ransac_smooth%d_normals" % iters)

    # source: beethoven_run.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)

    # source: beethoven_run.py
    ps_utils.display_surface(z)

    save_depth("task_5/ransac_smooth%d" % iters, title)

tasks.append(("Task 5: shiny_vase2", saved))


# ===========================================================================
# Task 6: Buddha
# ===========================================================================
print("Task 6: Buddha")
random.seed(0)
saved = []

# source: ps_utils.py
I, mask, S = ps_utils.read_data_file('data/Buddha')

# source: beethoven_run.py
# get indexes of non zero pixels in mask
nz = np.where(mask > 0)
m,n = mask.shape

# for each mask pixel, collect image data
J = np.zeros((10, len(nz[0])))
for i in range(10):
    # source: beethoven_run.py
    Ii = I[:,:,i]
    J[i,:] = Ii[nz]

# solve for M = rho*N
iS = la.pinv(S)
# source: beethoven_run.py
M = np.dot(iS, J)

M_woodham = M
results = [("woodham", "Woodham (pseudo-inverse)", M_woodham)]

# RANSAC instead of the pseudo-inverse
for t in [25.0, 50.0, 100.0]:
    M = M_woodham.copy()
    for p in range(len(nz[0])):
        # source: ps_utils.py
        res = ps_utils.ransac_3dvector((J[:,p], S), t, verbose=0)
        if res is not None and np.any(res[0]):
            M[:,p] = res[0]
    results.append(("ransac_t%g" % t, "RANSAC (threshold %g)" % t, M))

normals = {}
for name, title, M in results:
    # source: beethoven_run.py
    # get albedo as norm of M and normalize M
    Rho = la.norm(M, axis=0)
    N = M/np.tile(Rho, (3,1))

    # source: beethoven_run.py
    n1 = np.zeros((m,n))
    n2 = np.zeros((m,n))
    n3 = np.ones((m,n))
    n1[nz] = N[0,:]
    n2[nz] = N[1,:]
    n3[nz] = N[2,:]

    # albedo as a 2D image, filled in like n1
    albedo = np.zeros((m,n))
    albedo[nz] = Rho
    plt.imshow(albedo, cmap="gray")
    plt.title("Albedo, " + title)
    save("task_6/" + name + "_albedo")

    # source: beethoven_run.py
    _,(ax1,ax2,ax3) = plt.subplots(1,3)
    ax1.imshow(n1)
    ax2.imshow(n2)
    ax3.imshow(n3)
    plt.show()

    plt.suptitle("Normals, " + title)
    save("task_6/" + name + "_normals")

    # source: beethoven_run.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)

    # source: beethoven_run.py
    ps_utils.display_surface(z)

    save_depth("task_6/" + name, title)
    normals[name] = (n1, n2, n3)

# smooth the RANSAC normal field
r1, r2, r3 = normals["ransac_t25"]
for iters in [10, 50, 200]:
    # source: ps_utils.py
    n1, n2, n3 = ps_utils.smooth_normal_field(r1, r2, r3, mask, iters=iters)
    title = "RANSAC (threshold 25) + smoothing (%d iters)" % iters
    saved.append(None)  # no albedo: smoothing only changes the normals

    # source: beethoven_run.py
    _,(ax1,ax2,ax3) = plt.subplots(1,3)
    ax1.imshow(n1)
    ax2.imshow(n2)
    ax3.imshow(n3)
    plt.show()

    plt.suptitle("Normals, " + title)
    save("task_6/ransac_t25_smooth%d_normals" % iters)

    # source: beethoven_run.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)

    # source: beethoven_run.py
    ps_utils.display_surface(z)

    save_depth("task_6/ransac_t25_smooth%d" % iters, title)

tasks.append(("Task 6: Buddha", saved))


# ===========================================================================
# Task 7: face
# ===========================================================================
print("Task 7: face")
random.seed(0)
saved = []

# source: ps_utils.py
I, mask, S = ps_utils.read_data_file('data/face')

# source: beethoven_run.py
# get indexes of non zero pixels in mask
nz = np.where(mask > 0)
m,n = mask.shape

# for each mask pixel, collect image data
J = np.zeros((27, len(nz[0])))
for i in range(27):
    # source: beethoven_run.py
    Ii = I[:,:,i]
    J[i,:] = Ii[nz]

iS = la.pinv(S)
# source: beethoven_run.py
M = np.dot(iS, J)

# M via RANSAC, 1 pixel at a time
M_woodham = M
M = M_woodham.copy()
for p in range(len(nz[0])):
    # source: ps_utils.py
    res = ps_utils.ransac_3dvector((J[:,p], S), 10.0, verbose=0)
    if res is not None and np.any(res[0]):
        M[:,p] = res[0]

title = "RANSAC (threshold 10.0)"

# source: beethoven_run.py
# get albedo as norm of M and normalize M
Rho = la.norm(M, axis=0)
N = M/np.tile(Rho, (3,1))

# source: beethoven_run.py
n1 = np.zeros((m,n))
n2 = np.zeros((m,n))
n3 = np.ones((m,n))
n1[nz] = N[0,:]
n2[nz] = N[1,:]
n3[nz] = N[2,:]

# albedo as a 2D image
albedo = np.zeros((m,n))
albedo[nz] = Rho
plt.imshow(albedo, cmap="gray")
plt.title("Albedo, " + title)
save("task_7/ransac_albedo")

# source: beethoven_run.py
_,(ax1,ax2,ax3) = plt.subplots(1,3)
ax1.imshow(n1)
ax2.imshow(n2)
ax3.imshow(n3)
plt.show()

plt.suptitle("Normals, " + title)
save("task_7/ransac_normals")

# source: beethoven_run.py
z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
z = np.nan_to_num(z)

# source: beethoven_run.py
ps_utils.display_surface(z)

save_depth("task_7/ransac", title)

# smooth the RANSAC normal field, experimenting with iters
r1, r2, r3 = n1, n2, n3
for iters in [10, 50, 200]:
    # source: ps_utils.py
    n1, n2, n3 = ps_utils.smooth_normal_field(r1, r2, r3, mask, iters=iters)
    title = "RANSAC + smoothing (%d iters)" % iters
    saved.append(None)  # no albedo: smoothing only changes the normals

    # source: beethoven_run.py
    _,(ax1,ax2,ax3) = plt.subplots(1,3)
    ax1.imshow(n1)
    ax2.imshow(n2)
    ax3.imshow(n3)
    plt.show()

    plt.suptitle("Normals, " + title)
    save("task_7/ransac_smooth%d_normals" % iters)

    # source: beethoven_run.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)

    # source: beethoven_run.py
    ps_utils.display_surface(z)

    save_depth("task_7/ransac_smooth%d" % iters, title)

tasks.append(("Task 7: face", saved))


# ===========================================================================
# One mosaic per task: figures/task_N/mosaic.png
# ===========================================================================
for k, (title, files) in enumerate(tasks):
    mosaic(title, files, "figures/task_%d/mosaic.png" % (k + 5))
