"""
VIP Assignment 2: Filtering and edge detection.
"""

import math
import os
import cv2
# claude
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# setup: paths, input image and the scales used in every part
ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.path.join(ROOT, "images", "peppers.jpg")
OUT = os.path.join(ROOT, "results")
SIGMAS = [1, 2, 4, 8]  # sigma values (in pixels) required by the assignment


def load_image():
    # read as grayscale, crop the 1 pixel dark border and rescale to [0, 1]
    return cv2.imread(IMAGE, cv2.IMREAD_GRAYSCALE)[1:-1, 1:-1] / 255.0

#################
# scalespace.py #
#################

# source: scalespace.py
from numpy import inf as Inf
import numpy as np
from operator import add
import sys
if sys.version_info >= (3, 0):
    from functools import reduce


# if pyfftw is installed, use it,
# else default to numpy.fft
try:
    import pyfftw.interfaces.numpy_fft as fft
    from multiprocessing import cpu_count
    FFT_PACKAGE = "PYFFTW"
except:
    import numpy.fft as fft
    FFT_PACKAGE = "NUMPYFFT"


from math import pow, cos, sin

__author = "François Lauze"
__version = '0.7.1.1'


# Pi and sqrt(-1)
PI = np.pi
I = 1j



if FFT_PACKAGE == "PYFFTW":
    # number of threads to use in Fourier Transform,
    # by default, number of cores, modify if you want
    # to use less
    FFT_THREADS = cpu_count()
    def fftn(f): return fft.fftn(f, threads=FFT_THREADS)
    def ifftn(f): return fft.ifftn(f, threads=FFT_THREADS)
else:
    def fftn(f): return fft.fftn(f)
    def ifftn(f): return fft.ifftn(f)

# source: scalespace.py
def gss_fft(f, vectorial):
    """
    Compute Forward Fourier Transform of f using fftw3.

    Arguments:
    ----------
    f : numpy array
        spatial-domain function.
    vectorial: boolean
        True means the last dimension is vectorial,
        False means f is a scalar valued array.

    Returns:
    --------
        Forward Fourier transform of f.
    """
    ffdtype = complex if f.dtype in [float, complex] else 'complex64'
    if not vectorial:
        ff = fft.fftn(f)
    else:
        ff = np.zeros_like(f, dtype=ffdtype)
        vdim = f.shape[0]
        for v in range(vdim):
            ff[v] = fft.fftn(f[v])
    return ff
# gss_fft()

# source: scalespace.py
def gss_ifft(f, vectorial):
    """
    Compute Inverse Fourier Transform of f using fftw3.

    Arguments:
    ----------
    f : numpy array
        frequency-domain function.
    vectorial: boolean
        True means the last dimension is vectorial,
        False means f is a scalar valued array.

    Returns:
    --------
        Inverse Fourier transform of f.
    """

    #normfact = f.size if not vectorial else f[0,:].size

    if not vectorial:
        ff = fft.ifftn(f)
        #ff /= normfact
    else:
        vdim = f.shape[0]
        ff = np.zeros_like(f, dtype=f.dtype)
        for v in range(vdim):
            ff[v] = fft.ifftn(f[v])
        #ff /= normfact
    return ff.real

# source: scalespace.py
def _to_float_array(s, n, dtype=float, argname1='sigma', argname2='dim'):
    """
    Attempt at converting s to a (numpy) array of length n
    If s turns to be a scalar, just makes an array with repeating values of s n times.
    If s is not scalar, it should already be array like with len n.

    Arguments:
    ----------
    s : object
        stuff to be converted to a float array
    n : int
        positive integer, coding the length of the array
    Returns:
    --------
        array object or exception
    """

    try:
        s = np.array([float(s)]*n, dtype=dtype)
    except:
        try:
            s = np.array(s, dtype=dtype)
        except:
            return TypeError('Argument %s is not convertible to a numpy array.' % argname1)
        if len(s) != n:
            return ValueError('Length of argument %s does not match length of argument %s.' % (argname1, argname2))
    return s

# source: scalespace.py
def nbc_fourier(f, vectorial=False):
    """
    Reflective boundary conditions to be used with Fourier
    transform, mimicking Neumann BCs

    Arguments:
    ----------
    f : numpy array.
        input image to be symmetrised, dimension up to 3 plus a potential
        vectorial one.
    vectorial: boolean
        - False assumes scalar valued image
        - True assumes vector valued image, read from the FIRST dimension.
          (the reason is efficiency of Fourier transform).

    Returns:
    --------
        rf: image extended by reflections.

    Raises:
    -------
        ValueError if f is more than 3 dimensional.
        or if f is 1D with vectorial=True
    """

    dimf = len(f.shape)

    if ((dimf > 3 and not vectorial) or
        (dimf > 4 and vectorial) or
            (dimf == 1 and vectorial)):
        raise TypeError('Bad dimensions.')

    # I treat differently vectorial and non vectorial cases.
    if not vectorial:
        if dimf == 1:
            # there is no real notion of vertical or horizontal 1D image,
            # or more precisely it seems to be "horizontal" by default.
            # that's why I think I need hstack() there.
            rf = np.hstack((f, f[::-1]))
        elif dimf == 2:
            vf = np.vstack((f, f[::-1, :]))
            rf = np.hstack((vf, vf[:, ::-1]))
        else:
            vf = np.vstack((f, f[::-1, :, :]))
            hf = np.hstack((vf, vf[:, ::-1, :]))
            rf = np.concatenate((hf, hf[:, :, ::-1]), axis=2)

    else:
        if dimf == 2:
            # remark similar to the non vectorial case?
            rf = np.hstack((f, f[:, ::-1]))
        elif dimf == 3:
            vf = np.concatenate((f, f[:, ::-1, :]), axis=1)
            rf = np.concatenate((vf, vf[:, :, ::-1]), axis=2)
        else:
            vf = np.concatenate((f, f[:, ::-1, :, :]), axis=1)
            hf = np.concatenate((vf, vf[:, :, ::-1, :]), axis=2)
            rf = np.concatenate((hf, hf[:, :, :, ::-1]), axis=3)

    return rf
# nbc_fourier()

# source: scalespace.py
def derivative_filter_fourier(dim, order, dtype=float):
    """
    Derivative filter in Fourier domain. Classically,
    computing the Fourier transform of derivatives boils
    down to multiplication by simple polynomial functions in
    Fourier frequency variables

    with k_1 + ...+ k_n = k

    Fourier (d^k f/ d(x_1^k_1...dx_n^k_n))(w_1,...w_n) =
     << REMOVED THIS DOCSTRING LINE DUE TO INVALID ESCAPE SEQUENCE >>

    Arguments:
    ----------
    dim: numpy array.
        array of dimensions, at most 3.
    order: numpy array or list.
        derivative orders for each dimensions.
    dtype: numpy.dtype
        type of created array.

    Returns:
    --------
    D : numpy array.
        Fourier filter for this derivative

    Raises:
    -------
        ValueError if dimensions > 3 or if
        len(dim) != len(order)
    """

    ldim = len(dim)
    lorder = len(order)
    if ((ldim > 3 or lorder > 3) or (ldim != lorder)):
        raise ValueError('Incorrect dimensions or orders.')

    if ldim == 1:
        m = dim[0]//2
        k = order[0]
        omega = (np.hstack((range(m), range(-m, 0)))/(2.0*m))**k
        D = omega*((2*I*PI)**k)
    elif ldim == 2:
        m = dim[0]//2
        n = dim[1]//2
        k1, k2 = order
        fact = (2*I*PI)**(k1 + k2)
        omega1 = (np.hstack((range(m), range(-m, 0)))/(2.0*m))**k1
        omega2 = (np.hstack((range(n), range(-n, 0)))/(2.0*n))**k2
        D = (np.kron(omega1, omega2)*fact).reshape((2*m, 2*n))
    else:
        m = dim[0]//2
        n = dim[1]//2
        p = dim[2]//2
        k1, k2, k3 = order
        fact = (2*I*PI)**(k1 + k2 + k3)
        omega1 = (np.hstack((range(m), range(-m, 0)))/(2.0*m))**k1
        omega2 = (np.hstack((range(n), range(-n, 0)))/(2.0*n))**k2
        omega3 = (np.hstack((range(p), range(-p, 0)))/(2.0*p))**k3
        D = (np.kron(np.kron(omega1, omega2), omega3)
             * fact).reshape((2*m, 2*n, 2*p))

    if dtype is not float:
        D = D.astype(dtype)
    return D
# derivative_filter_fourier()

# source: scalespace.py
def gaussian_filter_fourier_dim1(m, sigma, dtype=float):
    """
    1 1D Gaussian filter in Fourier domain, size 2m
    The Fourier Transform of a Gaussian of standard deviation sigma
    is e^{-4pi^2 sigma^2 omega^2} (using signal processing definition of
    the Fourier transform)

    Arguments:
    ---------
    m: int
        half-array dimension
    sigma: float
        Gaussian standard deviation
    dtype: numpy.dtype
        base type of created array. default is float
    Returns
    -------
    1D filter, with dtype set to complex.
    """
    G = np.zeros(2*m, dtype=complex)
    if sigma == Inf:
        G[0] = 1.0
        return G
    M = (np.arange(m+1, dtype=float)/(2*m))**2
    G[:m+1] = np.exp(-M*2*(PI*sigma)**2)
    G[m:] = G[m:0:-1]
    if dtype is not float:
        G = G.astype(dtype)
    return G

# source: scalespace.py
def gaussian_filter_fourier(dim, sigma, dtype=float):
    """
    Gaussian filter in Fourier space.
    Computes the Fourier transform of a Gaussian with given dimensions and
    standard deviation

    Arguments:
    ----------
    dim : array-like
        array of dimensions of the filter array.
    sigma : float or array-like
        standard deviation of the filter.
        if float, isotropic filter. If array-like, it must have
        same length as dim, specifying axis smoothings.
    dtype: numpy.dtype
        base type of created array. default is float
    Returns:
    --------
    G : numpy array
        the Fourier transform of the Gaussian kernel.

    Raises:
    ------_
    ValueError if len(dim) > 3 or if sigma is array-like and
        len(sigma) differs from len(dim)
    TypeError is sigma is neither float compatible scalar or array.
    """
    if len(dim) > 3:
        raise ValueError('Incorrect number of dimensions.')

    sigma = _to_float_array(sigma, len(dim))
    if isinstance(sigma, Exception):
        raise sigma
    # hopefully sigma is now a float numpy array with correct length

    if len(dim) == 1:
        return gaussian_filter_fourier_dim1(dim[0]//2, sigma[0], dtype=dtype)
    elif len(dim) == 2:
        G0 = gaussian_filter_fourier_dim1(dim[0]//2, sigma[0], dtype=dtype)
        G1 = gaussian_filter_fourier_dim1(dim[1]//2, sigma[1], dtype=dtype)
        G0 = G0.reshape(G0.size, 1)  # fixed deprecation warning
        G1 = G1.reshape(1, G1.size)  # fixed deprecation warning
        return np.kron(G0, G1)
    else:
        G0 = gaussian_filter_fourier_dim1(dim[0]//2, sigma[0], dtype=dtype)
        G1 = gaussian_filter_fourier_dim1(dim[1]//2, sigma[1], dtype=dtype)
        G2 = gaussian_filter_fourier_dim1(dim[2]//2, sigma[2], dtype=dtype)

        G0 = G0.reshape(G0.size, 1, 1)  # fixed deprecation warning
        G1 = G1.reshape(1, G1.size, 1)  # fixed deprecation warning
        G2 = G2.reshape(1, 1, G2.size)  # fixed deprecation warning
        return np.kron(np.kron(G0, G1), G2)


# gaussian_filter_fourier()

# source: scalespace.py
def gss_remove_symmetry(f, vectorial):
    """
    Take the first half / quadrant / octant of f to get back to
    original function when the function f has been extended by
    mirror symmetries so as to simulate Neumann BCs.

    Internal function to the scalespace module.

    Arguments:
    ----------
    f : numpy array
        symmetrised function.
    vectorial: boolean
        True means the last dimension is vectorial,
        False means f is a scalar valued array.

    Returns:
    --------
        unsymmetrised function.
    """

    if not vectorial:
        if len(f.shape) == 1:
            m = f.shape[0]
            return f[:m//2]
        elif len(f.shape) == 2:
            m, n = f.shape
            return f[:m//2, :n//2]
        else:
            m, n, p = f.shape
            return f[:m//2, :n//2, :p//2]
    else:
        if len(f.shape) == 2:
            m = f.shape[1]
            return f[:, m//2]
        elif len(f.shape) == 3:
            m, n = f.shape[1:]
            return f[:, :m//2, :n//2]
        else:
            m, n, p = f.shape[1:]
            return f[:, m//2, n//2, p//2]
# gss_remove_symmetry

# source: scalespace.py
def gss_apply_filter_fourier(f, H, vectorial):
    """
    Applies the filter H to the image f in frequency domain, i.e.,
    pointwise multiplies f bu H, taking care of the potentially
    vector-valued structure of f.


    Arguments:
    ----------
    f : numpy array
        function to be filtered, in frequency domain.
    H : numpy array
        filter function, in frequency domain. Should have
        same dimensions as f (except for f's last one if
        f is vectorial.)
    vectorial: boolean
        True means the last dimension is vectorial,
        False means f is a scalar valued array.

    Returns:
    --------
        Frequency domain filtering of f by H.
    """
    if not vectorial:
        ff = f*H
    else:
        vdim = f.shape[0]
        ff = np.zeros(f.shape, dtype=complex)
        for v in range(vdim):
            ff[v, :] = f[v, :]*H
    return ff


# source: scalespace.py
def gaussian_scalespace(f, sigma, order=None, vectorial=False, vectorial_first=False, reflected=True, gamma=0.0):
    """
    Compute Gaussian scale space and Gaussian derivatives.

    This function computes Gaussian scale-space / Gaussian derivatives of an
    array, that can been seen as a scalar or vector valued function. Maximum
    dimensions are 3 (not counting the vectorial one).

    Arguments:
    ----------
    f : numpy array
        input function, its dimensions must be 1, 2, or 3, possibly including a
         vectorial one i.e. adding an extra dimension (thus up to 4).
         f must have dtype 'float' or 'float32'.
    sigma : float or array like
        standard deviation of the Gaussian kernel.
        if array like, the length of sigma must match the image dimension (1, 2 or 3)
        and it corresponds to standard deviations applied per axis.
    order : array-like, optional
        each line corresponds to a particular derivative to be computed. If
        array of order of derivatives of size (m,dim(f)). If not given, zero
        order derivative, i.e. plain scale-space.
    vectorial : boolean, optional
        specifies whether the first/last dimension should be considered as
        vectorial (i.e. f should be a vector valued function).
    vectorial_first: boolean
        True means that the vectorial dimension is the first one,
        False (default) means the last one.
    reflected: boolean
        True: mirror symmetries the function to mimic Neumann BCs
        False: do nothing, i.e., assume standard toric BCs.
    gamma: float
        scale normalisation factor: each k-th order derivative at scale sigma is
        multiplied by sigma^(k.gamma). `gamma` should be in [0,1], with 0 value
        meaning no scale normalisation. Note that in Lindeberg's work, t = sigma^2
        is normally used, so the scale normalisation factor is of the form t^{k.gamma/2).

    Returns:
    --------
    res : float(32) numpy or list of float numpy arrays.
        Gaussian scale-space or list of Gaussian derivatives, depending on
        order

    Raise:
    ------
    ValueError
        if some dimensions are incorrect or mismatch.
    TypeError:
        if non None order is not convertible to numpy array


    Example:
    --------
        We compute the Laplacian of Gaussian of a 2D or 3D image f, non vectorial, with
        reflected boundary conditions:

        # 2D image
        fxx, fyy = gaussian_scalespace(f, sigma, order=[[2,0],[0,2]])
        LoGf = fxx + fyy
        # the same, but work also for 3D
        from operator import add
        LoGf = reduce(add, gaussian_scalespace(f, sigma, order=2*np.eye(f.ndim)))

    """

    # check if order is array-like when not None
    if order is not None:
        try:
            order = np.array(order)
        except:
            raise TypeError('order parameter is not array-like.')

    # check dimensions of f and order.
    fdim = len(f.shape) if not vectorial else len(f.shape)-1
    if fdim > 3:
        raise ValueError('Bad dimension: dimension of f > 3.')
    if order is not None:
        if ((len(order.shape) == 1) or
            (len(order.shape) == 2 and order.shape[1] != fdim) or
                (len(order.shape) > 2)):
            raise ValueError('Bad dimensions: dimensions mismatch.')

    dim = f.shape if not vectorial else f.shape[1:
                                                ] if vectorial_first else f.shape[:-1]

    # if derivative order was not specified, set to 0
    # otherwise be sure that order.shape has the form
    # (m,dimf)
    if order is None:
        order = np.zeros((1, fdim))
    else:
        if len(order.shape) == 1:
            order = order.reshape(1, order.shape[0])  # fixed deprecation warning

    nb_filters = order.shape[0]

    # if reflected is False, I need to dimensions of f to be even,
    # because it is easier when constructing the filters; I don't
    # want to touch that part, so if at least one of the dimensions
    # fails to be even, raise an exception.
    if not reflected:
        if any((dim[i] % 2) == True for i in range(len(dim))):
            raise ValueError(
                "(non-vectorial) dimensions of f must be even when reflected=False.")

    # prepare data. If data is vectorial, the last dimension is rolled
    # to the first, so that Fourier transform will deal with contiguous
    # slices of data.
    if vectorial and not vectorial_first:
        f = np.rollaxis(f, fdim).copy()

    # Complexify f and applies mirroring symmetry if reflected == True
    ffdtype = complex if f.dtype is float else 'complex64'

    cf = f.astype(ffdtype)
    if reflected:
        cf = nbc_fourier(cf, vectorial)
        dim = cf.shape if not vectorial else cf.shape[1:]

    # Fourier transform it
    fcf = gss_fft(cf, vectorial)

    # Create the Fourier Gaussian filter
    G = gaussian_filter_fourier(dim, sigma, dtype=ffdtype)

    # Compute the different Fourier derivatives filters and apply them
    res = []
    for i in range(nb_filters):
        D = derivative_filter_fourier(dim, order[i, :], dtype=ffdtype)
        res.append(gss_apply_filter_fourier(fcf, G*D, vectorial))

    # Fourier transform back (and get real part)
    for i in range(nb_filters):
        res[i] = gss_ifft(res[i], vectorial)

    # Remove the reflected parts if reflected == True.
    # Unroll the vectorial part if necessary, and
    # create contiguous arrays from it.

    for i in range(nb_filters):
        if reflected:
            res[i] = gss_remove_symmetry(res[i], vectorial)
        if vectorial and not vectorial_first:
            res[i] = np.rollaxis(res[i], 0, len(res[i].shape)).copy()

    # apply scale normalisation if gamma != 0.0
    if gamma != 0.0:
        for i in range(nb_filters):
            total_derivative_order = order[i].sum()
            normalisation_factor = pow(sigma, total_derivative_order*gamma)
            res[i] *= normalisation_factor

    if nb_filters == 1:
        return res[0]
    else:
        return res
# gaussian_scalespace()



# part 0: 1d gaussian and derivative kernels
def part_0_kernels(s=4, n=128):
    delta = np.zeros((n, n))
    delta[n // 2, n // 2] = 1.0
    # kernels for g, dg/dx and d2g/dx2 (derivatives along axis 1, i.e. x)
    kernels = gaussian_scalespace(delta, s, order=[[0, 0], [0, 1], [0, 2]])

    x = np.arange(n) - n // 2
    keep = np.abs(x) <= 5 * s  # only plot +/-5 sigma
    # claude
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, k, t, name in zip(axes, kernels, [3.0, 3.4, 3.8], ["g", "g'", "g''"]):
        # the 2d kernel is separable, g(x, y) = g(x) g(y), so the centre row
        # divided by g(0) gives the 1d kernel along x
        row = k[n // 2] / kernels[0][n // 2].sum()
        ax.plot(x[keep] / s, row[keep], "o-", ms=3)
        ax.axvline(-t, color="tab:red", ls="--", lw=1)
        ax.axvline(t, color="tab:red", ls="--", lw=1)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(f"{name}(x), sigma = {s}, cut at ±{t}σ")
        ax.set_xlabel("x / sigma")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "0_kernels.png"), dpi=120)
    plt.close(fig)
    print("saved 0_kernels.png")
    print(f"mass outside cut: g {100*math.erfc(3/math.sqrt(2)):.2f}%, "
          f"g' {100*math.exp(-3.4**2/2):.2f}%, g'' {100*1.9*math.exp(-(3.8**2-1)/2):.2f}%")


# part 1: gaussian filtering
def part_1_gaussian(img):
    blurred = [gaussian_scalespace(img, s) for s in SIGMAS]

    # sanity check against opencv's spatial blur (kernel cut at +-3 sigma, reflected borders)
    for s, b in zip(SIGMAS, blurred):
        k = 2 * int(np.ceil(3 * s)) + 1
        ref = cv2.GaussianBlur(img, (k, k), s, borderType=cv2.BORDER_REFLECT)
        print(f"sigma={s}: max |Fourier - cv2.GaussianBlur| = {np.abs(b - ref).max():.1e}")

    # show the blurred images side by side on the same [0, 1] grey scale
    # claude
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(16, 4.3))
    for ax, s, b in zip(axes, SIGMAS, blurred):
        ax.imshow(b, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Gaussian, sigma = {s}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "1_gaussian.png"), dpi=120)
    plt.close(fig)
    print("saved 1_gaussian.png")


# part 2: gradient magnitude
def part_2_gradient(img):
    mags = []
    for s in SIGMAS:
        # first order gaussian derivatives along rows (y) and columns (x)
        Ly, Lx = gaussian_scalespace(img, s, order=[[1, 0], [0, 1]])
        mags.append(np.sqrt(Lx**2 + Ly**2))

    # each image is scaled to its own max for display; the true max is in the title
    # claude
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(16, 4.3))
    for ax, s, m in zip(axes, SIGMAS, mags):
        ax.imshow(m / m.max(), cmap="gray")
        ax.set_title(f"|grad L|, sigma = {s} (max {m.max():.3f})")
        ax.axis("off")
        print(f"sigma={s}: max |grad L| = {m.max():.3f}, sigma*max = {s*m.max():.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2_gradient.png"), dpi=120)
    plt.close(fig)
    print("saved 2_gradient.png")


# part 3: laplacian of gaussian
# copied from scalespace.py
def laplacian_of_gaussian(f, sigma, vectorial=False, vectorial_first=False, reflected=True, marginalize=False):
    """
    Laplacian of Gaussian.

    Arguments:
    ----------
    f : float numpy array
        array of dim 1, 2, 3, or 4. dim 1 is always scalar while dim 4 is always vectorial.
    sigma: float or array of floats-like
        Gaussian scale for evaluation of derivatives. If float array-like, its length
        must match f (non-vectorial) dimensions. This would be typically used to accomodate
        non square (resp. cubic) pixels (resp. voxels).
    vectorial: bool
        True means that the data is vectorial. The last dimension if vectorial_first is False
        or the first one if vectorial_first is True
        << REMOVED THIS DOCSTRING LINE DUE TO INVALID ESCAPE SEQUENCE >>
    vectorial_first: bool
        True means first dim encodes the vectorial values,
        False means last dim encodes the vectorial values, whenever it makes sense
    reflected: bool
        if True: reflected boundary conditions will be applied.
        if False, standard periodic are used (needs non vectorial dimensions to be even)
    marginalize: bool
        if True and vectorial is True, that returns hessian per vectorial dimensions
        if False, sum result over vectorial dimensions.

    Returns:
    --------
    logf: numpy array
        Laplacian of Gaussian array. If not marginalize and data array f is vectorial,
        or if data array f is scalar, same dimensions as f.
        if data array is vectorial and maginalize, the vectorial dimension disappears.

    Raises:
    -------
    ValueError, TypeError.
    """
    if (f.ndim <= 0) or (f.ndim > 4):
        raise TypeError(
            'Only dim 1 to 3, with maybe vectorial content images can be used.')
    n = f.ndim-1 if vectorial else f.ndim  # CHANGED: fixed swapped cases
    if n == 0:
        raise ValueError('A dimension 1 array cannot be vectorial.')
    elif n == 4:
        raise ValueError('A dimension 4 array must be vectorial.')

    ders = gaussian_scalespace(f, sigma, order=2*np.eye(n), vectorial=vectorial,
                               vectorial_first=vectorial_first, reflected=reflected)
    logf = reduce(add, ders)
    if marginalize and vectorial:
        axis = 0 if vectorial_first else -1
        np.sum(logf, axis=axis, out=logf)
    return logf


def part_3_laplacian_gaussian(img):
    logs = [s**2 * laplacian_of_gaussian(img, s) for s in SIGMAS]
    # log is signed, so map to [-1, 1] (grey = 0) using the 99.5th percentile of |log|
    # so that a few extreme pixels do not wash out the contrast
    # claude
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(16, 4.3))
    for ax, s, l in zip(axes, SIGMAS, logs):
        ax.imshow(np.clip(l / np.percentile(np.abs(l), 99.5), -1, 1), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"sigma² LoG, sigma = {s}")
        ax.axis("off")
        print(f"sigma={s}: 99.5th percentile of |sigma^2 LoG| = {np.percentile(np.abs(l), 99.5):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_log.png"), dpi=120)
    plt.close(fig)
    print("saved 3_log.png")


# part 4: canny edge detection
CANNY_SIGMA = 2
CANNY_LOW = 30
CANNY_HIGH = 90


def part_4_canny(img):
    # top row: vary sigma with fixed thresholds
    # bottom row: vary thresholds with fixed sigma
    settings = [(1, CANNY_LOW, CANNY_HIGH), (2, CANNY_LOW, CANNY_HIGH), (4, CANNY_LOW, CANNY_HIGH),
                (2, 10, 30), (2, CANNY_LOW, CANNY_HIGH), (2, 60, 180),
                (CANNY_SIGMA, CANNY_LOW, CANNY_HIGH)]  # last one is the final result
    edges = []
    for s, lo, hi in settings:
        # pre-smooth with our own gaussian, then convert to uint8 as cv2.Canny expects
        u8 = np.clip(gaussian_scalespace(img, s) * 255, 0, 255).astype(np.uint8)
        # cv2.Canny: 3x3 sobel gradients, exact l2 magnitude, non-maximum suppression
        # and hysteresis thresholding with (low, high); > 0 gives a boolean edge map
        edges.append(cv2.Canny(u8, lo, hi, apertureSize=3, L2gradient=True) > 0)

    for (s, lo, hi), e in zip(settings, edges):
        print(f"Canny sigma={s}, low={lo}, high={hi}: {100*e.mean():.1f}% edge pixels")

    # claude
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.6))
    for ax, (s, lo, hi), e in zip(axes.ravel(), settings, edges):
        # edge maps are inverted (~) so edges are drawn black on white
        ax.imshow(~e, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"sigma={s}, low={lo}, high={hi}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "4_canny.png"), dpi=120)
    plt.close(fig)
    print("saved 4_canny.png")

    # final result with the chosen parameters next to the input image
    # claude
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("input")
    axes[1].imshow(~edges[-1], cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Canny: sigma={CANNY_SIGMA}, low={CANNY_LOW}, high={CANNY_HIGH}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "4_canny_final.png"), dpi=120)
    plt.close(fig)
    print("saved 4_canny_final.png")


# main: runs every part and writes all figures to results/
def main():
    os.makedirs(OUT, exist_ok=True)
    img = load_image()

    part_0_kernels()
    part_1_gaussian(img)
    part_2_gradient(img)
    part_3_laplacian_gaussian(img)
    part_4_canny(img)


if __name__ == "__main__":
    main()
