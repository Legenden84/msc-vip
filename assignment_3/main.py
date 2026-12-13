# -*- coding: utf-8 -*-
"""
Assignment 3: Photometric stereo. Main script that reproduces all results.

Run:
    python main.py            # saved PNGs + one overview window per task
    python main.py --no-show  # only save PNGs to figures/

Requires numpy, scipy, matplotlib (mayavi optional). The provided ps_utils.py
and .mat files are read from the data/ subfolder next to main.py.
"""

import os
import sys
import random

import numpy as np
import numpy.linalg as la
import warnings
import matplotlib
SHOW = "--no-show" not in sys.argv
SCREEN_BACKEND = matplotlib.get_backend()  # used only for the overview windows
matplotlib.use("Agg")  # all result figures are drawn off-screen and saved
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, DATA_DIR)
import ps_utils  # noqa: E402  (the provided module)

FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
VIEWS = [(25, -60), (25, 30), (60, 120), (5, -150)]  # (elev, azim) for saved 3D views
THRESHOLDS_T6 = [25.0, 50.0, 100.0]  # RANSAC thresholds tried on Buddha (>= 25.0)
SMOOTH_T6 = 25.0                     # RANSAC result that task 6 smooths
ITERS_T7 = [10, 50, 200]             # smoothing iterations tried on face


# ===========================================================================
# Task 5 helper functions
# ===========================================================================
def save(name, close=True):
    """Save the current figure as figures/<name>; name may include a task folder."""
    path = os.path.join(FIG_DIR, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    if close:
        plt.close()


# source: beethoven_run.py
def load_J(dataset):
    """Load a dataset and build J (K x nz), as in beethoven_run.py."""
    # source: ps_utils.py
    I, mask, S = ps_utils.read_data_file(os.path.join(DATA_DIR, dataset))
    K = I.shape[2]
    nz = np.where(mask > 0)
    J = np.zeros((K, len(nz[0])))
    for i in range(K):
        Ii = I[:, :, i]
        J[i, :] = Ii[nz]
    return J, mask, S, nz


# source: beethoven_run.py
def woodham(J, S):
    """M = S^-1 J (3 lights) or S^+ J (more lights)."""
    iS = la.inv(S) if S.shape[0] == 3 else la.pinv(S)
    return np.dot(iS, J)


def ransac_estimate(J, S, threshold):
    """Replace Woodham's first step by ps_utils.ransac_3dvector, pixel by pixel.
    Returns M (3 x nz) and the number of inlier images per pixel."""
    M = np.zeros((3, J.shape[1]))
    n_inliers = np.zeros(J.shape[1])
    fallback = woodham(J, S)
    n_fallback = 0
    for p in range(J.shape[1]):
        # source: ps_utils.py
        res = ps_utils.ransac_3dvector((J[:, p], S), threshold, verbose=0)
        # no usable 3-light subset, or the zero vector (shadowed pixel: the zero
        # measurements agree on m = 0 and win the vote): keep Woodham
        if res is None or not np.any(res[0]):
            M[:, p] = fallback[:, p]
            n_inliers[p] = J.shape[0]
            n_fallback += 1
        else:
            M[:, p] = res[0]
            n_inliers[p] = len(res[1])
    print(f"  RANSAC (threshold {threshold:g}): Woodham fallback for "
          f"{n_fallback} of {J.shape[1]} pixels")
    return M, n_inliers


# source: beethoven_run.py
def albedo_normals(M, mask, nz):
    """Albedo and normal images from M, as in beethoven_run.py."""
    m, n = mask.shape
    Rho = la.norm(M, axis=0)
    N = M / np.tile(Rho, (3, 1))
    n1 = np.zeros((m, n))
    n2 = np.zeros((m, n))
    n3 = np.ones((m, n))
    n1[nz] = N[0, :]
    n2[nz] = N[1, :]
    n3[nz] = N[2, :]
    albedo = np.zeros((m, n))
    albedo[nz] = Rho
    return albedo, n1, n2, n3


def show_albedo(albedo, label, tag):
    plt.figure()
    plt.imshow(albedo, cmap="gray")
    plt.colorbar()
    plt.title(f"Albedo, {label}")
    save(f"{tag}_albedo.png")


# source: beethoven_run.py
def show_normals(n1, n2, n3, label, tag):
    _, (ax1, ax2, ax3) = plt.subplots(1, 3)
    ax1.imshow(n1); ax1.set_title("n1")
    ax2.imshow(n2); ax2.set_title("n2")
    ax3.imshow(n3); ax3.set_title("n3")
    plt.suptitle(f"Normals, {label}")
    save(f"{tag}_normals.png")


# source: beethoven_run.py
def show_depth(n1, n2, n3, mask, label, tag):
    """Integrate and display depth, as in beethoven_run.py; also save 4 viewpoints."""
    # source: ps_utils.py
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)
    # display_surface() calls plt.show(), which does nothing off-screen (Agg)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
        ps_utils.display_surface(z)
    if ps_utils.surf_backend != "mayavi":
        ax = plt.gcf().axes[0]
        plt.gcf().suptitle(f"Depth, {label}")
        for elev, azim in VIEWS:
            ax.view_init(elev=elev, azim=azim)
            save(f"{tag}_depth_e{elev}_a{azim}.png", close=False)
        plt.close()
    return z


def show_all(M, mask, nz, label, tag):
    albedo, n1, n2, n3 = albedo_normals(M, mask, nz)
    show_albedo(albedo, label, tag)
    show_normals(n1, n2, n3, label, tag)
    show_depth(n1, n2, n3, mask, label, tag)
    return albedo, n1, n2, n3


def show_smoothed(n1, n2, n3, mask, iters_list, label, tag):
    for iters in iters_list:
        # source: ps_utils.py
        s1, s2, s3 = ps_utils.smooth_normal_field(n1, n2, n3, mask, iters=iters)
        lab = f"{label} + smoothing ({iters} iters)"
        show_normals(s1, s2, s3, lab, f"{tag}_smooth{iters}")
        show_depth(s1, s2, s3, mask, lab, f"{tag}_smooth{iters}")


def show_inliers(n_inliers, mask, nz, K, label, tag):
    """Image of how many of the K images RANSAC kept as inliers per pixel."""
    inl = np.zeros(mask.shape)
    inl[nz] = n_inliers
    plt.figure()
    plt.imshow(inl, vmin=0, vmax=K)
    plt.colorbar()
    plt.title(f"{label}: inlier images per pixel")
    save(f"{tag}_inliers.png")


def compare_normals(M_w, M_r, label):
    """Print the angle between Woodham's and RANSAC's normals (degrees)."""
    N_w = M_w / la.norm(M_w, axis=0)
    N_r = M_r / la.norm(M_r, axis=0)
    angle = np.degrees(np.arccos(np.clip(np.sum(N_w * N_r, axis=0), -1, 1)))
    print(f"Woodham vs {label} normals: mean {angle.mean():.2f} deg, "
          f"max {angle.max():.2f} deg")


def show_overview(title, grid):
    """AI declaration: helper to show a grid of images with captions, one overview per task."""
    rows, cols = len(grid), len(grid[0])
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.3 * rows))
    for ax, (fname, caption) in zip(axes.flat, [c for row in grid for c in row]):
        ax.imshow(plt.imread(os.path.join(FIG_DIR, fname)))
        ax.set_title(caption, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()


def task5():
    print("\nTask 5: shiny_vase2")
    random.seed(0)                     # reproducible RANSAC
    J, mask, S, nz = load_J("shiny_vase2.mat")

    # Woodham with the pseudo-inverse: M = S^+ J
    M_w = woodham(J, S)
    show_all(M_w, mask, nz, "Woodham (pseudo-inverse)", "task_5/woodham")

    # RANSAC instead of the pseudo-inverse (threshold must not exceed 2.0)
    M_r, n_inliers = ransac_estimate(J, S, threshold=2.0)
    _, n1, n2, n3 = show_all(M_r, mask, nz, "RANSAC (threshold 2.0)", "task_5/ransac")

    # how many of the 22 images RANSAC kept per pixel (rejected = highlights/shadows)
    show_inliers(n_inliers, mask, nz, J.shape[0], "RANSAC", "task_5/ransac")
    compare_normals(M_w, M_r, "RANSAC")

    # smooth the RANSAC normal field, experimenting with iters
    show_smoothed(n1, n2, n3, mask, [10, 50, 200], "RANSAC", "task_5/ransac")

    # columns: Woodham | RANSAC | RANSAC + smoothing (all PNGs are in figures/task_5/)
    return ("Task 5: shiny_vase2", [
        [("task_5/woodham_albedo.png", "Albedo, Woodham"),
         ("task_5/ransac_albedo.png", "Albedo, RANSAC"),
         ("task_5/ransac_inliers.png", "RANSAC inliers per pixel")],
        [("task_5/woodham_normals.png", "Normals, Woodham"),
         ("task_5/ransac_normals.png", "Normals, RANSAC"),
         ("task_5/ransac_smooth200_normals.png", "Normals, RANSAC + smoothing (200)")],
        [("task_5/woodham_depth_e25_a-60.png", "Depth, Woodham"),
         ("task_5/ransac_depth_e25_a-60.png", "Depth, RANSAC"),
         ("task_5/ransac_smooth200_depth_e25_a-60.png", "Depth, RANSAC + smoothing (200)")],
    ])


# ===========================================================================
# Task 6: Buddha (10 images, real data)
# ===========================================================================
def task6():
    print("\nTask 6: Buddha")
    random.seed(0)                     # reproducible RANSAC
    J, mask, S, nz = load_J("Buddha.mat")

    # Woodham with the pseudo-inverse: M = S^+ J
    M_w = woodham(J, S)
    show_all(M_w, mask, nz, "Woodham (pseudo-inverse)", "task_6/woodham")

    # RANSAC instead of the pseudo-inverse (threshold must be at least 25.0);
    # experiment with the threshold
    results = {}
    for t in THRESHOLDS_T6:
        label = f"RANSAC (threshold {t:g})"
        tag = f"task_6/ransac_t{t:g}"
        M_r, n_inliers = ransac_estimate(J, S, threshold=t)
        results[t] = show_all(M_r, mask, nz, label, tag)
        show_inliers(n_inliers, mask, nz, J.shape[0], label, tag)
        compare_normals(M_w, M_r, label)
        print(f"  mean inliers per pixel: {n_inliers.mean():.2f} of {J.shape[0]}")

    # smooth the RANSAC normal field, experimenting with iters
    _, n1, n2, n3 = results[SMOOTH_T6]
    show_smoothed(n1, n2, n3, mask, [10, 50, 200], f"RANSAC (threshold {SMOOTH_T6:g})",
                  f"task_6/ransac_t{SMOOTH_T6:g}")

    # columns: Woodham | RANSAC | RANSAC + smoothing (all PNGs are in figures/task_6/)
    r = f"task_6/ransac_t{SMOOTH_T6:g}"
    return ("Task 6: Buddha", [
        [("task_6/woodham_albedo.png", "Albedo, Woodham"),
         (f"{r}_albedo.png", f"Albedo, RANSAC ({SMOOTH_T6:g})"),
         (f"{r}_inliers.png", f"RANSAC ({SMOOTH_T6:g}) inliers per pixel")],
        [("task_6/woodham_normals.png", "Normals, Woodham"),
         (f"{r}_normals.png", f"Normals, RANSAC ({SMOOTH_T6:g})"),
         (f"{r}_smooth200_normals.png", "Normals, RANSAC + smoothing (200)")],
        [("task_6/woodham_depth_e25_a-60.png", "Depth, Woodham"),
         (f"{r}_depth_e25_a-60.png", f"Depth, RANSAC ({SMOOTH_T6:g})"),
         (f"{r}_smooth200_depth_e25_a-60.png", "Depth, RANSAC + smoothing (200)")],
    ])


# ===========================================================================
# Task 7: face (27 images, real data)
# ===========================================================================
def task7():
    print("\nTask 7: face")
    random.seed(0)                     # reproducible RANSAC
    J, mask, S, nz = load_J("face.mat")

    # M via RANSAC with threshold 10.0 (no Woodham step asked for here)
    label = "RANSAC (threshold 10)"
    M_r, n_inliers = ransac_estimate(J, S, threshold=10.0)
    _, n1, n2, n3 = show_all(M_r, mask, nz, label, "task_7/ransac")
    show_inliers(n_inliers, mask, nz, J.shape[0], label, "task_7/ransac")
    compare_normals(woodham(J, S), M_r, label)
    print(f"  mean inliers per pixel: {n_inliers.mean():.2f} of {J.shape[0]}")

    # smooth the RANSAC normal field, experimenting with iters
    show_smoothed(n1, n2, n3, mask, ITERS_T7, label, "task_7/ransac")

    # row 1: RANSAC result; row 2: depth after more and more smoothing, seen from
    # above (elev 60, azim 120), the view where the facial features show best
    r = "task_7/ransac"
    return ("Task 7: face", [
        [(f"{r}_albedo.png", "Albedo, RANSAC (10)"),
         (f"{r}_inliers.png", "RANSAC (10) inliers per pixel"),
         (f"{r}_normals.png", "Normals, RANSAC (10)")],
        [(f"{r}_depth_e60_a120.png", "Depth, RANSAC (10)")]
        + [(f"{r}_smooth{i}_depth_e60_a120.png", f"Depth, smoothing ({i})")
           for i in ITERS_T7[-2:]],
    ])


# ===========================================================================
# Run everything
# ===========================================================================
if __name__ == "__main__":
    overviews = []
    overviews.append(task5())
    overviews.append(task6())
    overviews.append(task7())
    if SHOW:
        plt.switch_backend(SCREEN_BACKEND)
        for title, grid in overviews:
            show_overview(title, grid)
        plt.show()
