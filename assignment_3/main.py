# -*- coding: utf-8 -*-
"""
Assignment 3: Photometric stereo. Main script that reproduces all results.

Run:
    python main.py            # interactive windows + saved PNGs
    python main.py --no-show  # only save PNGs to figures/

Requires numpy, scipy, matplotlib (mayavi optional). The provided ps_utils.py
and .mat files must be next to main.py or in a DataAndCodeAssignment3 subfolder.
"""

import os
import sys
import random

import numpy as np
import numpy.linalg as la
import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = HERE if os.path.isfile(os.path.join(HERE, "ps_utils.py")) \
    else os.path.join(HERE, "DataAndCodeAssignment3")
sys.path.insert(0, DATA_DIR)
import ps_utils  # noqa: E402  (the provided module)

FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
VIEWS = [(25, -60), (25, 30), (60, 120), (5, -150)]  # (elev, azim) for saved 3D views


# ===========================================================================
# Shared helpers (steps from the provided beethoven_run.py, made reusable)
# ===========================================================================
def save(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=110, bbox_inches="tight")


def load_J(dataset):
    """Load a dataset and build J (K x nz), as in beethoven_run.py."""
    I, mask, S = ps_utils.read_data_file(os.path.join(DATA_DIR, dataset))
    K = I.shape[2]
    nz = np.where(mask > 0)
    J = np.zeros((K, len(nz[0])))
    for i in range(K):
        Ii = I[:, :, i]
        J[i, :] = Ii[nz]
    return J, mask, S, nz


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
    for p in range(J.shape[1]):
        res = ps_utils.ransac_3dvector((J[:, p], S), threshold, verbose=0)
        if res is None:          # no usable 3-light subset: keep Woodham
            M[:, p] = fallback[:, p]
            n_inliers[p] = J.shape[0]
        else:
            M[:, p] = res[0]
            n_inliers[p] = len(res[1])
    return M, n_inliers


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
    save(f"albedo_{tag}.png")


def show_normals(n1, n2, n3, label, tag):
    _, (ax1, ax2, ax3) = plt.subplots(1, 3)
    ax1.imshow(n1); ax1.set_title("n1")
    ax2.imshow(n2); ax2.set_title("n2")
    ax3.imshow(n3); ax3.set_title("n3")
    plt.suptitle(f"Normals, {label}")
    save(f"normals_{tag}.png")


def show_depth(n1, n2, n3, mask, label, tag):
    """Integrate and display depth, as in beethoven_run.py; also save 4 viewpoints."""
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
    z = np.nan_to_num(z)
    ps_utils.display_surface(z)
    if ps_utils.surf_backend != "mayavi":
        ax = plt.gcf().axes[0]
        plt.gcf().suptitle(f"Depth, {label}")
        for elev, azim in VIEWS:
            ax.view_init(elev=elev, azim=azim)
            save(f"depth_{tag}_e{elev}_a{azim}.png")
    return z


def show_all(M, mask, nz, label, tag):
    albedo, n1, n2, n3 = albedo_normals(M, mask, nz)
    show_albedo(albedo, label, tag)
    show_normals(n1, n2, n3, label, tag)
    show_depth(n1, n2, n3, mask, label, tag)
    return albedo, n1, n2, n3


def show_smoothed(n1, n2, n3, mask, iters_list, label, tag):
    """Smooth a normal field with ps_utils.smooth_normal_field for several iters."""
    for iters in iters_list:
        s1, s2, s3 = ps_utils.smooth_normal_field(n1, n2, n3, mask, iters=iters)
        lab = f"{label} + smoothing ({iters} iters)"
        show_normals(s1, s2, s3, lab, f"{tag}_smooth{iters}")
        show_depth(s1, s2, s3, mask, lab, f"{tag}_smooth{iters}")


# ===========================================================================
# Task 5: shiny_vase2 (22 images, specular highlights)
# ===========================================================================
def task5():
    print("\n=== Task 5: shiny_vase2 ===")
    random.seed(0)                     # reproducible RANSAC
    J, mask, S, nz = load_J("shiny_vase2.mat")

    # Woodham with the pseudo-inverse: M = S^+ J
    M_w = woodham(J, S)
    show_all(M_w, mask, nz, "Woodham (pseudo-inverse)", "t5_woodham")

    # RANSAC instead of the pseudo-inverse (threshold must not exceed 2.0)
    M_r, n_inliers = ransac_estimate(J, S, threshold=2.0)
    _, n1, n2, n3 = show_all(M_r, mask, nz, "RANSAC (threshold 2.0)", "t5_ransac")

    # how many of the 22 images RANSAC kept per pixel (rejected = highlights/shadows)
    inl = np.zeros(mask.shape)
    inl[nz] = n_inliers
    plt.figure()
    plt.imshow(inl, vmin=0, vmax=J.shape[0])
    plt.colorbar()
    plt.title("RANSAC: inlier images per pixel")
    save("t5_ransac_inliers.png")

    N_w = M_w / la.norm(M_w, axis=0)
    N_r = M_r / la.norm(M_r, axis=0)
    angle = np.degrees(np.arccos(np.clip(np.sum(N_w * N_r, axis=0), -1, 1)))
    print(f"Woodham vs RANSAC normals: mean {angle.mean():.2f} deg, "
          f"max {angle.max():.2f} deg")

    # smooth the RANSAC normal field, experimenting with iters
    show_smoothed(n1, n2, n3, mask, [10, 50, 200], "RANSAC", "t5_ransac")


# ===========================================================================
# Run everything
# ===========================================================================
if __name__ == "__main__":
    task5()
    # task6()
    # task7()
    if "--no-show" not in sys.argv:
        plt.show()
