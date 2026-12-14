import os
import sys
import random
import warnings
import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
sys.path.insert(0, "data")  # import ps_utils.py

# source: beethoven_run.py
import numpy as np
import ps_utils
import numpy.linalg as la
import matplotlib.pyplot as plt


def save(name, close=True):
    # AI declaration: helper that saves a figure to a PNG file
    os.makedirs(os.path.dirname("figures/" + name), exist_ok=True)
    plt.savefig("figures/" + name + ".png", dpi=100, bbox_inches="tight")
    if close:
        plt.close()
    saved.append("figures/" + name + ".png")


def save_depth(name, title):
    # AI declaration: helper that saves a 3D surface plot to a PNG file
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


tasks = []

# ===========================================================================
# Tasks 2,3, and 4: Beethoven, mat_vase, shiny_vase (3 images each)
# sources: beethoven_run.py (masking, J, M, albedo/normals, depth)
#          ps_utils.py, and helpers save/save_depth
# ===========================================================================
def reconstruct(M, nz, shape):
    """Split M = rho*N into a 2D albedo image and the normal field."""
    Rho = la.norm(M, axis=0)
    N = M / np.maximum(Rho, 1e-12)  # avoid dividing by zero on black pixels

    albedo = np.zeros(shape)
    albedo[nz] = Rho
    n1, n2, n3 = np.zeros(shape), np.zeros(shape), np.ones(shape)
    n1[nz], n2[nz], n3[nz] = N
    return albedo, (n1, n2, n3)


def plot_albedo(albedo, name, title):
    plt.imshow(albedo, cmap="gray")
    plt.title("Albedo, " + title)
    save(name + "_albedo")


def plot_shape(normals, mask, name, title):
    """Save the normal components and the depth surface from two viewpoints."""
    _, axes = plt.subplots(1, 3)
    for ax, comp, label in zip(axes, normals, ["n1", "n2", "n3"]):
        ax.imshow(comp)
        ax.set_title(label)
    plt.suptitle("Normals, " + title)
    save(name + "_normals")

    z = np.nan_to_num(ps_utils.unbiased_integrate(*normals, mask))
    ps_utils.display_surface(z)
    save_depth(name, title)


for task, dataset in [(2, "Beethoven"), (3, "mat_vase"), (4, "shiny_vase")]:
    print("Task %d: %s" % (task, dataset))
    random.seed(0)
    saved = []

    I, mask, S = ps_utils.read_data_file("data/" + dataset)
    nz = np.where(mask > 0)
    J = np.array([I[:, :, i][nz] for i in range(I.shape[2])])  # (3, number of pixels)

    # Woodham: M = S^-1 J
    M_woodham = la.inv(S) @ J
    albedo, normals = reconstruct(M_woodham, nz, mask.shape)
    name = "task_%d/woodham" % task
    plot_albedo(albedo, name, "Woodham")
    plot_shape(normals, mask, name, "Woodham")

    if task == 4:
        # RANSAC, one pixel at a time, with Woodham as fallback
        M = M_woodham.copy()
        failed = 0
        for p in range(J.shape[1]):
            res = ps_utils.ransac_3dvector((J[:, p], S), 2.0, verbose=0)
            if res is not None and np.any(res[0]):
                M[:, p] = res[0]
            else:
                failed += 1
        print("  RANSAC fell back to Woodham on %d of %d pixels" % (failed, J.shape[1]))
        print("  largest difference from Woodham: %g" % np.abs(M - M_woodham).max())

        albedo, normals = reconstruct(M, nz, mask.shape)
        name = "task_4/ransac"
        plot_albedo(albedo, name, "RANSAC (threshold 2.0)")
        plot_shape(normals, mask, name, "RANSAC (threshold 2.0)")

        for iters in [10, 50, 200]:
            smoothed = ps_utils.smooth_normal_field(*normals, mask, iters=iters)
            saved.append(None)  # smoothing does not change the albedo
            plot_shape(smoothed, mask, "task_4/ransac_smooth%d" % iters,
                       "RANSAC + smoothing (%d iters)" % iters)

    tasks.append(("Task %d: %s" % (task, dataset), saved))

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
# AI declaration: figure mosaic per task
# ===========================================================================
for title, files in tasks:
    number = title.split()[1].rstrip(":")
    mosaic(title, files, "figures/task_%s/mosaic.png" % number)
