#!/usr/bin/env python3
"""
Pulse creation routines.
"""

import functools
import logging
from dataclasses import dataclass
from typing import Callable, Sequence, Tuple, Union

import numpy as np
from jess.calculators import median_abs_deviation_med, to_dtype
from jess.fitters import median_fitter
from scipy import integrate, interpolate, ndimage, signal, special, stats

from . import calculate

# Scattering times of tail kept in a pulse's window and in scatter_profile's
# kernels. A tail cut at L tau loses exp(-L) of its flux (3e-7 at 15), and its
# mean, over what is kept, moves earlier by tau * L * exp(-L) / (1 - exp(-L)):
# 0.27% of tau at L = 8, 5e-6 of tau at 15.
SCATTER_TAIL = 15
# Default power of frequency the scattering time scales with (thin screen,
# Gaussian density fluctuations); a Kolmogorov spectrum gives -4.4.
SCATTER_INDEX = -4.0


# pylint: disable=invalid-name
def gaussian(domain: np.ndarray, mu: float, sig: float) -> np.ndarray:
    """
    A Gaussian Function.

    Args:
        domain: Domain to calculate the Gaussian.

        mu: Center location.

        sig: Pulse width.

    Returns:
        Gaussian evaluated over x.
    """
    return np.exp(-np.power(domain - mu, 2.0) / (2 * np.power(sig, 2.0)))


def skewed_gauss(
    x: np.ndarray,
    y: np.ndarray,
    x_mu: float,
    y_mu: float,
    x_sig: float,
    y_sig: float,
    theta: float,
) -> np.ndarray:
    """
    Two dimensional Gaussian with an angle theta.

    Args:
        x: Horizontal Domain from np.meshgrid.

        y: Vertical Domain from np.meshgrid.

        x_mu: Horizontal Location.

        y_mu: Vertical Distance.

        x_sig: Horizontal sigma.

        y_sig: Vertical Sigma.

        theta: Rotation angle increasing counterclockwise [radians].

    Returns:
        2D gaussian with amplitude one.

    Notes:
        Based on
        https://docs.astropy.org/en/stable/api/astropy.modeling.functional_models.Gaussian2D.html
    """

    cos_t_2 = np.cos(theta) ** 2
    sin_t_2 = np.sin(theta) ** 2
    sin_2t = np.sin(2.0 * theta)
    xstd_2 = x_sig**2
    ystd_2 = y_sig**2
    xdiff = x - x_mu
    ydiff = y - y_mu

    a = 0.5 * ((cos_t_2 / xstd_2) + (sin_t_2 / ystd_2))
    b = 0.5 * ((sin_2t / xstd_2) - (sin_2t / ystd_2))
    c = 0.5 * ((sin_t_2 / xstd_2) + (cos_t_2 / ystd_2))

    return np.exp(-((a * xdiff**2) + (b * xdiff * ydiff) + (c * ydiff**2)))


def _check_widths(*widths) -> None:
    """
    Raise ValueError unless every width is positive.
    """
    for width in widths:
        if np.any(np.asarray(width) <= 0):
            raise ValueError(f"Widths must be positive, got {width}")


def gaussian_sample_average(domain: np.ndarray, mu: float, sig: float) -> np.ndarray:
    """
    The Gaussian of `gaussian` averaged over unit-width samples.

    Sample n covers n - 1/2 to n + 1/2, so each value is the pulse's flux in
    that sample. The total is sig * sqrt(2 pi) for any width; for sig of a few
    samples or more the values equal `gaussian` to within about
    1 / (24 sig**2). A pulse narrower than a sample is not lost or moved to a
    whole sample, as point values would do: its flux is shared between the
    samples it falls in.

    Args:
        domain: Sample positions.

        mu: Center location, need not be a whole sample.

        sig: Width [samples], need not be a whole number.

    Returns:
        Average of the amplitude-one Gaussian over each sample.
    """
    _check_widths(sig)
    scale = np.sqrt(2) * sig
    upper = special.erf((domain + 0.5 - mu) / scale)
    lower = special.erf((domain - 0.5 - mu) / scale)
    return sig * np.sqrt(np.pi / 2) * (upper - lower)


def skewed_gauss_sample_average(
    x: np.ndarray,
    y: np.ndarray,
    x_mu: float,
    y_mu: float,
    x_sig: float,
    y_sig: float,
    theta: float,
    smear: Union[float, np.ndarray] = 0.0,
    tau: Union[float, np.ndarray] = 0.0,
) -> np.ndarray:
    """
    The 2D Gaussian of `skewed_gauss` averaged over unit-width samples in y.

    At a fixed x the rotated Gaussian is a 1D Gaussian in y, so the average
    over each y sample (y - 1/2 to y + 1/2) is exact for any angle. x is
    evaluated at points. Equals `skewed_gauss` for widths of a few samples or
    more, and stays right for pulses narrower than a sample or centred between
    samples.

    With smear > 0 the Gaussian is first convolved with a unit-area boxcar
    smear samples wide, centred on it (intra-channel dispersion smearing). This
    is also exact for any width, including widths under a sample: it adds
    smear**2 / 12 to the variance in y and keeps the total and the centre.

    With tau > 0 it is also convolved with a one-sided exponential tail
    exp(-y / tau) / tau (scattering), exactly (exgauss_sample_average): this
    moves the centre in y by tau and keeps the total.

    Args:
        x: Horizontal Domain from np.meshgrid.

        y: Vertical Domain from np.meshgrid.

        x_mu: Horizontal Location.

        y_mu: Vertical Location, need not be a whole sample.

        x_sig: Horizontal sigma.

        y_sig: Vertical sigma, need not be a whole number.

        theta: Rotation angle increasing counterclockwise [radians].

        smear: Width of the boxcar in y [samples], scalar or broadcastable
               against x and y, e.g. one per channel (Optional).

        tau: Scattering time in y [samples], scalar or broadcastable against
             x and y, e.g. one per channel (Optional).

    Returns:
        2D Gaussian with amplitude one (before smearing), averaged over each
        y sample.
    """
    _check_widths(x_sig, y_sig)
    cos_t_2 = np.cos(theta) ** 2
    sin_t_2 = np.sin(theta) ** 2
    sin_2t = np.sin(2.0 * theta)
    xstd_2 = x_sig**2
    ystd_2 = y_sig**2
    a = 0.5 * ((cos_t_2 / xstd_2) + (sin_t_2 / ystd_2))
    b = 0.5 * ((sin_2t / xstd_2) - (sin_2t / ystd_2))
    c = 0.5 * ((sin_t_2 / xstd_2) + (cos_t_2 / ystd_2))
    xdiff = x - x_mu
    # a x^2 + b x y + c y^2 = c (y + b x / 2c)^2 + (a - b^2 / 4c) x^2
    y_center = y_mu - b * xdiff / (2 * c)
    amplitude = np.exp(-(a - b**2 / (4 * c)) * xdiff**2)
    root_c = np.sqrt(c)
    if np.any(np.asarray(tau) > 0):
        # at each x, a 1D Gaussian in y with sigma 1 / sqrt(2c)
        return amplitude * exgauss_sample_average(
            y, y_center, 1 / (np.sqrt(2) * root_c), tau, smear
        )
    z_upper = root_c * (y + 0.5 - y_center)
    z_lower = root_c * (y - 0.5 - y_center)
    sample_sum = special.erf(z_upper) - special.erf(z_lower)
    smear = np.asarray(smear, dtype=float)
    if np.any(smear < 0):
        raise ValueError(f"Smearing widths must be non-negative, got {smear}")
    # half the boxcar in units of z; below 1e-4 the smearing changes the
    # variance by under 1e-9 sigma^2 and the exact formula loses precision
    half = root_c * smear / 2
    smeared = half > 1e-4
    if np.any(smeared):
        safe_half = np.where(smeared, half, 1.0)
        # the average of erf over the boxcar, from its antiderivative
        boxcar_sum = _erf_antiderivative_sum(
            z_upper + safe_half,
            z_upper - safe_half,
            z_lower + safe_half,
            z_lower - safe_half,
        ) / (2 * safe_half)
        sample_sum = np.where(smeared, np.maximum(boxcar_sum, 0), sample_sum)
    return amplitude * np.sqrt(np.pi) / (2 * root_c) * sample_sum


def _erf_antiderivative_sum(
    z_a: np.ndarray, z_b: np.ndarray, z_c: np.ndarray, z_d: np.ndarray
) -> np.ndarray:
    """
    F(z_a) - F(z_b) - F(z_c) + F(z_d) for F(z) = z erf(z) + exp(-z^2) / sqrt(pi),
    whose derivative is erf(z), with z_a >= z_b, z_c >= z_d.

    F(z) = |z| + G(z), where G = exp(-z^2) / sqrt(pi) - |z| erfc(|z|) decays in
    the tails. The |z| terms cancel exactly when all four have the same sign,
    so they are left out there, keeping the far tails accurate.
    """

    def decaying(z):
        abs_z = np.abs(z)
        return np.exp(-(z**2)) / np.sqrt(np.pi) - abs_z * special.erfc(abs_z)

    linear = np.abs(z_a) - np.abs(z_b) - np.abs(z_c) + np.abs(z_d)
    linear = np.where((z_d >= 0) | (z_a <= 0), 0.0, linear)
    return linear + decaying(z_a) - decaying(z_b) - decaying(z_c) + decaying(z_d)


def _exgauss_cdf(z: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    CDF of a unit Gaussian convolved with a one-sided exponential tail of
    scale 1 / r, at z (both in units of the Gaussian's sigma; r = sigma / tau,
    np.inf for no tail):

        Phi(z) - exp(r**2 / 2 - r z) Phi(z - r).

    The second term is written with erfcx, so it neither overflows for long
    tails (small r) nor loses precision for short ones (large r).
    """
    x = (r - z) / np.sqrt(2)
    gauss = np.exp(-0.5 * z * z)
    with np.errstate(over="ignore", invalid="ignore"):
        late = 0.5 * gauss * special.erfcx(np.maximum(x, 0))
        early = np.exp(r * (0.5 * r - z)) - 0.5 * gauss * special.erfcx(
            np.maximum(-x, 0)
        )
    return special.ndtr(z) - np.where(x >= 0, late, early)


def _exgauss_antiderivative_sum(
    z_a: np.ndarray, z_b: np.ndarray, z_c: np.ndarray, z_d: np.ndarray, r: np.ndarray
) -> np.ndarray:
    """
    A(z_a) - A(z_b) - A(z_c) + A(z_d) for A, the antiderivative of
    _exgauss_cdf in z, with z_a the largest and z_d the smallest.

    A(z) = z Phi(z) + phi(z) - F(z) / r, with F = _exgauss_cdf: the
    derivative of exp(r**2 / 2 - r z) Phi(z - r) is r times itself minus
    phi(z), so its integral is (Phi - F) / r. z Phi(z) + phi(z) is
    max(z, 0) plus a part that decays in both tails; the max(z, 0) terms
    cancel exactly when all four have the same sign, so they are left out
    there, keeping the far tails accurate.
    """

    def decaying(z):
        abs_z = np.abs(z)
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - abs_z * special.ndtr(-abs_z)

    linear = (
        np.maximum(z_a, 0)
        - np.maximum(z_b, 0)
        - np.maximum(z_c, 0)
        + np.maximum(z_d, 0)
    )
    linear = np.where((z_d >= 0) | (z_a <= 0), 0.0, linear)
    tail = (
        _exgauss_cdf(z_a, r)
        - _exgauss_cdf(z_b, r)
        - _exgauss_cdf(z_c, r)
        + _exgauss_cdf(z_d, r)
    )
    return (
        linear
        + decaying(z_a)
        - decaying(z_b)
        - decaying(z_c)
        + decaying(z_d)
        - tail / r
    )


def exgauss_sample_average(
    domain: np.ndarray,
    mu: Union[float, np.ndarray],
    sig: float,
    tau: Union[float, np.ndarray],
    smear: Union[float, np.ndarray] = 0.0,
) -> np.ndarray:
    """
    A scattered Gaussian averaged over unit-width samples: the Gaussian of
    `gaussian` convolved with a unit-area boxcar smear samples wide
    (intra-channel dispersion smearing, optional) and with a one-sided
    exponential tail exp(-t / tau) / tau (scattering), then averaged over each
    sample (sample n covers n - 1/2 to n + 1/2).

    Exact for any widths, including those under a sample: the total is
    sig * sqrt(2 pi), as for `gaussian_sample_average`, the centroid is
    mu + tau, and the variance sig**2 + tau**2 + smear**2 / 12 (plus 1/12 from
    the sample averaging). A discrete convolution of sampled profiles gets the
    delay of a tail under a sample wrong.

    Args:
        domain: Sample positions.

        mu: Centre of the Gaussian, need not be a whole sample.

        sig: Width of the Gaussian [samples].

        tau: Scattering time [samples], scalar or broadcastable against
             domain, e.g. one per channel; 0 for no tail.

        smear: Width of the boxcar [samples], scalar or broadcastable
               (Optional).

    Returns:
        Average of the amplitude-one Gaussian, smeared and scattered, over
        each sample.
    """
    _check_widths(sig)
    tau = np.asarray(tau, dtype=float)
    smear = np.asarray(smear, dtype=float)
    if np.any(tau < 0):
        raise ValueError(f"Scattering times must be non-negative, got {tau}")
    if np.any(smear < 0):
        raise ValueError(f"Smearing widths must be non-negative, got {smear}")
    r = np.where(tau > 0, sig / np.where(tau > 0, tau, 1.0), np.inf)
    z_upper = (domain + 0.5 - mu) / sig
    z_lower = (domain - 0.5 - mu) / sig
    sample_sum = _exgauss_cdf(z_upper, r) - _exgauss_cdf(z_lower, r)
    # half the boxcar in units of sig; below 1e-4 the smearing changes the
    # variance by under 1e-8 sig^2 and the exact formula loses precision
    half = smear / (2 * sig)
    smeared = half > 1e-4
    if np.any(smeared):
        safe_half = np.where(smeared, half, 1.0)
        boxcar_sum = _exgauss_antiderivative_sum(
            z_upper + safe_half,
            z_upper - safe_half,
            z_lower + safe_half,
            z_lower - safe_half,
            r,
        ) / (2 * safe_half)
        sample_sum = np.where(smeared, boxcar_sum, sample_sum)
    return sig * np.sqrt(2 * np.pi) * np.maximum(sample_sum, 0)


def pulse_with_tail(times: np.ndarray, tau: float = 50) -> np.ndarray:
    """
    Create a Gaussian Pulse with a scattering tail.

    Args:
        Times: Time array.

        tau: Width parameter (Optional).

    Returns:
        pulse profile.

    Notes:
    Based on
    Ian P. Williamson, Pulse Broadening due to Multiple Scattering
    in the Interstellar Medium
    https://academic.oup.com/mnras/article/157/1/55/2604596

    I tried moving the center to match the other Gaussian,
    but this slows down the rvs sampler by a factor of ~4.

    Example:
    times = np.linspace(1, 256, 256)
    pulse = create.pulse_with_tail(times, 50)
    """
    # center: int = 0
    # times -= center
    logging.debug("Creating pulse with exponential tail, tau: %f", tau)
    # return np.where(
    #     times < 0,
    #     0,
    #     np.sqrt(np.pi * tau / (4 * times ** 3))
    #     * np.exp(-np.pi ** 2 * tau / (16 * times)),
    # )
    return np.sqrt(np.pi * tau / (4 * times**3)) * np.exp(
        -np.pi**2 * tau / (16 * times)
    )


def uniform_locations(
    start: int,
    stop: int,
    num_locations: int,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Locations based on uniform sampling.

    Args:
        start: Start index.

        stop: Stop index.

        num_locations: The number of locations to generate.

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        Location indices for one axis.
    """
    logging.debug("Creating %i uniform pulse locations", num_locations)

    # The 0.4 makes the rounds on the final sections
    locations = calculate.get_rng(rng).uniform(
        start - 0.4, stop - 0.4, size=num_locations
    )
    np.around(locations, out=locations)
    np.clip(locations, start, stop - 1, out=locations)
    return locations.astype(int)


def _normalize_pulse_with_tail(times: np.ndarray, tau: float) -> float:
    """
    Find the normalization constant for pulse with scatter tail.

    Args:
        Times: Time sample locations.

        tau: Pulse width.

    Returns:
        Normalization constant.

    Note:
        based on Harry45
    """
    # center: int
    norm_constant = integrate.simpson(pulse_with_tail(times, tau=tau), times)
    logging.debug("Normalization constant is %f", norm_constant)
    return norm_constant


class pulse_with_tail_dist(stats.rv_continuous):
    """
    Class to create a pulse with a tail.

    Args:
        rv_continuous class

    Thanks to
    https://harry45.github.io/blog/2016/10/Sampling-From-Any-Distribution
    """

    def _pdf(self, times: np.ndarray, tau: float, norm_const: float):
        """
        The pdf is the pulse_with_tail function.

        Args:
            times: Time index.

            tau: Pulse width.

            norm_constant: Normalization Constant.

        Returns:
            Values sampled from pulse with tail distribution.
        """
        # center: int
        return (1.0 / norm_const) * pulse_with_tail(times, tau=tau)


def gauss_with_tail_cdf(
    times: np.ndarray, tau: float, rng: Union[np.random.Generator, int, None] = None
) -> np.ndarray:
    """
    Calculate the time locations for a Gaussian pulse with exponential tail.

    Args:
        times: Array with times to consider.

        tau: Pulse width.

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        Values sampled from pulse with tail distribution.

    Notes:
        based on
        https://harry45.github.io/blog/2016/10/Sampling-From-Any-Distribution
    """
    #  center:int
    logging.debug("Sampling Gauss with tail, tau: %f", tau)
    pulse_cdf = np.cumsum(pulse_with_tail(times, tau=tau))
    pulse_cdf /= np.max(pulse_cdf)
    cdf_interp = interpolate.interp1d(pulse_cdf, times)

    # need some epsilon b/c 0 in not interpolated
    uniform_rand = calculate.get_rng(rng).uniform(0.001, 1, len(times))
    return cdf_interp(uniform_rand)


def arbitrary_array_cdf(
    array: np.ndarray,
    locations: float,
    num_samples: int,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Draw locations with probabilities proportional to an array.

    Args:
        array: Weight of each location (a pulse profile or flattened pulse).

        locations: The location each weight belongs to.

        num_samples: Number of locations to draw.

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        num_samples locations; locations[i] is drawn with probability
        array[i] / array.sum().

    Notes:
        Inverse-CDF sampling, based on
        https://harry45.github.io/blog/2016/10/Sampling-From-Any-Distribution
        but drawing each index from the cumulative weights directly. The
        previous version interpolated locations along the CDF and left them to
        be rounded, which gave location i the probability
        (array[i] + array[i + 1]) / 2: a shift of half a step towards lower
        indices, and an error whenever the first weight was more than 0.1% of
        the total.
    """
    logging.debug("Sampling given array")
    array = np.asarray(array, dtype=float)
    array_min = array.min()
    if array_min < -0.01:
        raise ValueError(
            "Probability array must be non-negative! "
            + f"Found minimum value {array_min}."
        )
    if array_min < 0:
        # not in place: the array is often the caller's pulse profile
        array = array - array_min
        logging.warning(
            "Probability array must be non-negative!"
            + " Added %f to the pdf to enforce this."
            + " Maybe numerical precision or something bad!",
            -array_min,
        )

    pulse_cdf = np.cumsum(array)
    pulse_cdf /= pulse_cdf[-1]
    uniform_rand = calculate.get_rng(rng).uniform(0, 1, num_samples)
    # index i is drawn when pulse_cdf[i - 1] <= u < pulse_cdf[i], so with
    # probability array[i]; zero weights are never drawn
    indices = np.searchsorted(pulse_cdf, uniform_rand, side="right")
    indices = np.minimum(indices, len(pulse_cdf) - 1)
    return np.asarray(locations, dtype=float)[indices]


def gauss_with_tail_locations(
    start: int,
    stop: int,
    tau: int,
    num_locations: int,
    back_end: str = "cdf",
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Locations based on Gaussian with an exponential tail.
    You probably want to use GaussPulse or Simple Gauss pulse.
    This provides a comparison between the cdf and rvs samplers.

    Args:
        start: Start index.

        stop: Stop index.

        sigma: Gaussian sigma.

        num_locations: The number of locations to generate.

        back_end: How the samples are calculated [rvs] uses the rv_continuous class,
                  cdf creates a CDF an linearly interpolates it. The latter is
                  much faster. (Optional)

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        Location indices for one axis.

    Example:
        gauss_with_tail_locations(0.1, 1024, 20, int(5e2), back_end="rvs")
    """
    # center: int = None,
    # if center is None:
    #     center = (stop - start) // 2
    #     logging.debug("Center not given, will set center to %i")

    time_indices = np.linspace(start, stop, num_locations)
    back_end = back_end.casefold()
    if back_end == "cdf":
        locations = gauss_with_tail_cdf(time_indices, tau=tau, rng=rng)
    elif back_end == "rvs":
        pulse_distribution = pulse_with_tail_dist(
            name="pulse_distribution", a=start, b=stop
        )
        norm_const = _normalize_pulse_with_tail(time_indices, tau=tau)
        locations = pulse_distribution.rvs(
            tau=tau,
            norm_const=norm_const,
            size=num_locations,
            # scipy would seed a legacy RandomState from an int; use a Generator
            random_state=None if rng is None else calculate.get_rng(rng),
        )
    else:
        raise NotImplementedError(f"{back_end} is not avaliable")

    np.around(locations, out=locations)
    np.clip(locations, start, stop - 1, out=locations)
    return locations.astype(int)


def build_pulse(
    num_times: int,
    num_chans: int,
    locations: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """
    Build the pulse from locations tuple.

    Args:
        num_times: Length of the time samples axis.

        num_chans: Length of channel axis.

        locations: Locations of the points to increase the energy
                   given as two arrays.

    Returns:
        2D float array with the pulse, time on the ventricle
        axis.

    Example:
        pulse = build_pulse(10, 10, [[2, 2, 2], [2, 0, 2]]) will
        make a point value 2 at pulse[2,2] and one at pulse[2,0]
    """

    array = np.zeros((num_times, num_chans), dtype=np.uint32)
    # https://stackoverflow.com/a/45711530
    np.add.at(array, locations, 1)

    total_power = array.sum()
    if total_power != len(locations[0]):
        raise RuntimeError("Total power of the pulse is incorrect!")

    logging.debug("Created pulse with total counts %f", total_power)

    return array


def spectral_index(
    chan_freqs: np.ndarray, freq_ref: float, spectral_index_alpha: float
) -> np.ndarray:
    """
    Add spectral index to pulse profile.

    Args:
        frequencies: Frequencies of the bandpass.

        freq_ref: Reference frequency.

        spectral index: Spectral index.

    Returns:
        Pulse profile modulated by spectral index.
    """
    return (chan_freqs / freq_ref) ** spectral_index_alpha


def scintillation(
    chan_freqs: np.ndarray, freq_ref: float, nscint: int = 3, phi: float = 0
) -> np.ndarray:
    """
    Adds Scintillation that is abs(cos(band)).

    Args:
        chan_freqs: Array of channel Frequencies.

        freq_freq: Reference Frequency.

        nscint: Number of scintills (Optional).

        phi: Phase of of scintillation (Optional).

    Returns:
        Scintillation intensities.

    Notes:
        Similar to https://arxiv.org/abs/2003.14272
        and
        https://github.com/liamconnor/injectfrb/blob/a4dd5f22438ba7bdfaa2eb792eb54736cde53fed/injectfrb/simulate_frb.py#L77
        added abs as it seems more relativistic to me
    """
    logging.debug("Scintillating with nscint %i and phi %f", nscint, phi)

    envelope = np.abs(np.cos(2 * np.pi * nscint * (chan_freqs / freq_ref) ** 2 + phi))
    return envelope


def scattering_times(
    chan_freqs: np.ndarray,
    ref_freq: float,
    tau: float = 1.0,
    index: float = SCATTER_INDEX,
) -> np.ndarray:
    """
    Scattering time of each channel, tau * (chan_freqs / ref_freq)**index.

    Args:
        chan_freqs: Channel frequencies [MHz].

        ref_freq: Frequency at which the scattering time is tau [MHz].

        tau: Scattering time at ref_freq [samples] (Optional).

        index: Power of frequency the scattering time scales with (Optional).
               -4 by default; -4.4 for a Kolmogorov spectrum of turbulence.

    Returns:
        Scattering time of each channel [samples].
    """
    if not ref_freq > 0:
        raise ValueError(f"ref_freq must be positive, got {ref_freq}")
    return tau * (np.asarray(chan_freqs, dtype=float) / ref_freq) ** float(index)


def scatter_profile(
    chan_freqs: np.ndarray,
    ref_freq: float,
    tau: float = 1.0,
    num_times: Union[int, None] = None,
    index: float = SCATTER_INDEX,
) -> np.ndarray:
    """
    Exponential scattering kernels, one per channel.

    The scattering time scales as frequency**index: channel i has the kernel
    exp(-t / tau_i) / tau_i with tau_i = tau * (chan_freqs[i] / ref_freq)**index,
    starting at t = 0. Sample n of a kernel holds the tail weighted by a
    triangle that peaks at n and reaches zero at n - 1 and n + 1: the tail's
    flux at a time between two samples is shared between them in proportion
    to how near it is, as when a sampled pulse is shifted by a fraction of a
    sample by linear interpolation. So the kernel's mean delay is exactly
    tau_i, also when tau_i is under a sample, and convolving a sampled pulse
    with it delays the pulse by tau_i. Each kernel has unit area, so
    scattering keeps each channel's energy.

    Convolving with these kernels widens a pulse by a little more than the
    tail does: by up to a quarter sample squared in variance. GaussPulse and
    SimpleGaussPulse do not use them; they build the scattered pulse exactly
    (exgauss_sample_average).

    Args:
        chan_freqs: Channel frequencies [MHz].

        ref_freq: Frequency at which the scattering time is tau [MHz].

        tau: Scattering time at ref_freq [samples] (Optional).

        num_times: Length of the kernels [samples] (Optional). Default:
                   long enough for SCATTER_TAIL (15) scattering times of the
                   most scattered channel. A kernel cut short is renormalised
                   to unit area, which moves its mean earlier (see
                   SCATTER_TAIL).

        index: Power of frequency the scattering time scales with (Optional).

    Return:
        Kernels with shape (num_times, len(chan_freqs)).

    Notes:
        Replaces a version based on
        https://github.com/liamconnor/injectfrb/blob/a4dd5f22438ba7bdfaa2eb792eb54736cde53fed/injectfrb/simulate_frb.py#L111
        that mixed the channel and time axes, so every channel got the same tail.
    """
    tau_nu = scattering_times(np.atleast_1d(chan_freqs), ref_freq, tau, index)
    if num_times is None:
        num_times = int(np.ceil(SCATTER_TAIL * max(tau_nu.max(), 0))) + 1
    if tau <= 0:
        kernels = np.zeros((num_times, tau_nu.size))
        kernels[0] = 1
        return kernels
    samples = np.arange(num_times)[:, None]
    # integral of the tail times the triangle about each sample: for n >= 1,
    # tau (exp(-(n - 1) / tau) - 2 exp(-n / tau) + exp(-(n + 1) / tau)),
    # written so it neither overflows for short tails nor cancels for long ones
    step = np.expm1(-1 / tau_nu)
    kernels = tau_nu * np.exp(-np.clip(samples - 1, 0, None) / tau_nu) * step**2
    # sample 0 has only the half triangle after t = 0
    kernels[0] = 1 + tau_nu * step
    return kernels / kernels.sum(axis=0)


def apply_scatter_profile(
    time_profile: np.ndarray,
    chan_freqs: np.ndarray,
    ref_freq: float,
    tau: float = 1.0,
    axis: Union[None, int] = None,
    index: float = SCATTER_INDEX,
) -> np.ndarray:
    """
    Scatter a pulse with an exponential tail.

    Args:
        time_profile: 1D time profile (axis=None), or 2D pulse with time
                      along axis 0 and one column per channel (axis=0).

        chan_freqs: Channel frequencies [MHz].

        ref_freq: Frequency at which the scattering time is tau [MHz].

        tau: Scattering time at ref_freq [samples] (Optional).

        axis: None for a 1D profile, scattered with the tail at ref_freq;
              0 for a 2D pulse, each channel scattered with its own tail,
              tau * (chan_freqs / ref_freq)**index (Optional).

        index: Power of frequency the scattering time scales with (Optional).

    Return:
        Scattered pulse, scaled to a maximum of one.
    """
    num_times = len(time_profile)
    if axis is None:
        kernel = scatter_profile(np.array([ref_freq]), ref_freq, tau, num_times, index)[
            :, 0
        ]
    elif axis == 0:
        kernel = scatter_profile(chan_freqs, ref_freq, tau, num_times, index)
    else:
        raise NotImplementedError(f"{axis=} is not implemented!")

    scattered = signal.fftconvolve(time_profile, kernel, "full", axes=0)[:num_times]
    # FFT round-off can leave tiny negative values where the pulse is zero
    scattered = np.clip(scattered, 0, None)
    return scattered / scattered.max()


def frequency_coordinates(chan_freqs: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Channel positions on a frequency axis, in units of the channel width.

    Counted up from the lowest channel frequency, so a frequency maps to the
    same position whether the channels ascend or descend. Use this to place
    a profile given in MHz on the channel axis.

    Args:
        chan_freqs: Channel frequencies [MHz], in either order.

    Returns:
        Channel width [MHz], position of each channel.
    """
    channel_bw = np.abs(chan_freqs[0] - chan_freqs[1])
    return channel_bw, np.around((chan_freqs - chan_freqs.min()) / channel_bw)


def optimal_boxcar_width(
    time_profile: np.ndarray, boxcar_widths: np.ndarray
) -> np.int64:
    """
    Find the best boxcar width for a given time profile and array
    of boxcar widths.

    Args:
        time_profile: The time profile of the pulse.

        boxcar_widths: Array of boxcar widths.

    Returns:
        Length of the optimal boxcar.
    """
    powers = calculate.boxcar_convolved(
        time_profile=time_profile, boxcar_widths=boxcar_widths
    )
    # Get the last index of the larget value, this will be the one most robust to Gauss
    # noise
    max_idx = len(powers) - np.argmax(powers[::-1]) - 1
    return boxcar_widths[max_idx]


def _tilted_time_extent(
    x_lo: float,
    x_hi: float,
    x_mu: float,
    x_sig: float,
    y_sig: float,
    theta: float,
    num_sigma: float = 4.0,
) -> Tuple[float, float]:
    """
    Time span of a `skewed_gauss` component over channels x_lo to x_hi.

    At channel x the component is a Gaussian in time centred at
    y_mu - b (x - x_mu) / 2c with sigma 1 / sqrt(2c) (see
    `skewed_gauss_sample_average`), so over the band it runs from the earliest
    to the latest of those centres, num_sigma sigmas either side.

    Args:
        x_lo, x_hi: First and last channel position.

        x_mu, x_sig, y_sig, theta: The component, as in `skewed_gauss`.

        num_sigma: Sigmas to include either side (Optional).

    Returns:
        Start and end of the component relative to y_mu [samples].
    """
    cos_t_2 = np.cos(theta) ** 2
    sin_t_2 = np.sin(theta) ** 2
    sin_2t = np.sin(2.0 * theta)
    b = 0.5 * ((sin_2t / x_sig**2) - (sin_2t / y_sig**2))
    c = 0.5 * ((sin_t_2 / x_sig**2) + (cos_t_2 / y_sig**2))
    # only channels within num_sigma of the frequency peak matter; beyond that
    # the component has faded. Its spread in frequency is
    # 1 / sqrt(2 (a - b^2 / 4c)) = sqrt(x_sig^2 cos^2 + y_sig^2 sin^2)
    x_spread = np.sqrt(x_sig**2 * cos_t_2 + y_sig**2 * sin_t_2)
    x_ends = np.clip(
        np.array([x_lo, x_hi], dtype=float),
        x_mu - num_sigma * x_spread,
        x_mu + num_sigma * x_spread,
    )
    centres = -b * (x_ends - x_mu) / (2 * c)
    half = num_sigma / np.sqrt(2 * c)
    return float(centres.min() - half), float(centres.max() + half)


def _split_delays(
    dm: float, chan_freqs: np.ndarray, tsamp: float, exact: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split each channel's dispersion delay into whole samples and a fraction.

    Args:
        dm: Dispersion Measure [pc/cm^3].

        chan_freqs: Channel frequencies [MHz], in either order.

        tsamp: Sampling time [second].

        exact: If True, whole = floor(delay) and the fraction (0 to 1 sample)
               is left for the pulse profile to carry. If False, the delays
               are rounded to whole samples and the fractions are zero.

    Returns:
        Whole-sample delays (int), fractions [samples], both per channel and
        measured from the highest frequency.
    """
    delays = calculate.dispersion_delays_samples(dm, chan_freqs, tsamp)
    whole = np.floor(delays) if exact else np.round(delays)
    fractions = delays - whole if exact else np.zeros_like(delays)
    return whole.astype(np.int64), fractions


def _sample_dispersed(
    pulse_pdf: np.ndarray,
    whole_delays: np.ndarray,
    nsamp: int,
    dtype: type,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Sample a 2D pulse pdf and delay each channel by whole samples.

    Args:
        pulse_pdf: Pulse pdf with time along axis 0, one column per channel,
                   including any fractional-sample delays.

        whole_delays: Whole-sample delay of each channel.

        nsamp: Number of counts to draw.

        dtype: Data type of the result.

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        Dispersed pulse, len(pulse_pdf) + max(whole_delays) samples long.
    """
    flat = pulse_pdf.ravel()
    locations = arbitrary_array_cdf(
        flat, locations=np.arange(len(flat)), num_samples=nsamp, rng=rng
    )
    locations = to_dtype(locations, dtype=int)
    locations = np.unravel_index(locations, pulse_pdf.shape)
    pulse_array = build_pulse(pulse_pdf.shape[0], pulse_pdf.shape[1], locations)
    return calculate.shift_channels(pulse_array, whole_delays, dtype=dtype)


def _expected_dispersed(
    pulse_pdf: np.ndarray, whole_delays: np.ndarray, energy: float
) -> np.ndarray:
    """
    The mean of _sample_dispersed: the pdf scaled to a total of energy and
    delayed by whole samples.

    Args:
        pulse_pdf: Pulse pdf with time along axis 0, one column per channel,
                   including any fractional-sample delays.

        whole_delays: Whole-sample delay of each channel.

        energy: Total of the returned pulse.

    Returns:
        Dispersed pulse as floats, the same shape as a sampled pulse.
    """
    pdf = np.clip(np.asarray(pulse_pdf, dtype=float), 0, None)
    return calculate.shift_channels(energy * pdf / pdf.sum(), whole_delays)


def _scattering_reference(
    chan_freqs: np.ndarray, tau_ref_freq: Union[float, None]
) -> float:
    """
    The frequency at which a pulse's tau is its scattering time [MHz]:
    tau_ref_freq if given, else the middle channel, chan_freqs[nchans // 2].
    """
    if tau_ref_freq is None:
        return float(chan_freqs[len(chan_freqs) // 2])
    if not tau_ref_freq > 0:
        raise ValueError(f"tau_ref_freq must be positive, got {tau_ref_freq}")
    return float(tau_ref_freq)


@dataclass
class SimpleGaussPulse:
    """
    Create a pulse from Gaussians in time and frequency.
    The time and frequency profiles are created with the
    object. To sample use .sample_pulse(nsamps)
    to sample the pulse.

    Args:
        sigma_time: Time sigma in seconds.

        dm: Dispersion Measure [pc/cm^3].

        tau: Scattering time [samples] at tau_ref_freq. For a scattering
             time t in seconds, tau = t / tsamp. Time and frequency are
             independent in this class, so every channel gets the same
             exponential tail, the one at the middle channel's frequency,
             chan_freqs[nchans // 2]. Use GaussPulse for a tail that grows
             towards low frequencies.

        sigma_freq: Frequency Sigma [MHz].

        center_freq: Center Frequency [MHz].

        chan_freq: Array of channel frequencies [MHz].

        tsamp: sampling time of dynamic spectra [second].

        spectra_index_alpha: spectral index around center_freq.

        nscint: Number of scintills.

        phi: Pase of of scintillation.

        bandpass: Scale frequency structure with bandpass if
                   not None (Optional).

        tau_ref_freq: Frequency at which the scattering time is tau [MHz]
                      (Optional). Default: the middle channel's frequency,
                      chan_freqs[nchans // 2]. Give it (1000 for the usual
                      tau at 1 GHz) to make tau independent of the channels.

        scatter_index: Power of frequency the scattering time scales with
                       (Optional). -4 by default; -4.4 for Kolmogorov
                       turbulence.
    """

    sigma_time: float
    sigma_freq: float
    center_freq: float
    dm: float
    tau: float
    chan_freqs: np.ndarray
    tsamp: float
    spectral_index_alpha: float
    nscint: int
    phi: float
    bandpass: Union[np.ndarray, None] = None
    tau_ref_freq: Union[float, None] = None
    scatter_index: float = SCATTER_INDEX

    def __post_init__(self):
        """
        Create the pulse time and frequency profiles when
        the instance is created.
        """
        self.create_pulse()

    @property
    def pulse_center(self) -> np.int64:
        """
        The location of the pulse maximum in time samples.

        Args:
            None.

        Returns:
            Index of pulse maximum.
        """
        return self.pulse_time_profile.argmax()

    @functools.cached_property
    def optimal_boxcar_width(self) -> np.int64:
        """
        Find the optimal boxcar width.

        Args:
            None.

        Returns:
            Optimal Boxcar width.
        """
        boxcar_widths = np.arange(1, self.pulse_width)
        return optimal_boxcar_width(
            time_profile=self.pulse_time_profile, boxcar_widths=boxcar_widths
        )

    def create_pulse(self) -> None:
        """
        Create the pulse.
        """
        logging.debug("Creating time profile.")

        # widths and centres are not rounded to whole samples or channels:
        # the profiles are averaged over each sample instead
        sigma_time_samples = self.sigma_time / self.tsamp
        _check_widths(sigma_time_samples)
        self._sigma_time_samples = sigma_time_samples
        # each channel's dispersion delay: whole samples, applied when sampling,
        # and the fraction of a sample, carried by the pulse profile
        self.dispersion_shifts, self.dispersion_fractions = _split_delays(
            self.dm, self.chan_freqs, self.tsamp
        )
        # the one tail every channel gets: the middle channel's
        self._tail_freq = float(self.chan_freqs[len(self.chan_freqs) // 2])
        self._tail_tau = float(
            scattering_times(
                self._tail_freq,
                _scattering_reference(self.chan_freqs, self.tau_ref_freq),
                self.tau,
                self.scatter_index,
            )
        )
        self.gauss_width = int(np.ceil(8 * sigma_time_samples)) + 1
        self.pulse_width = int(
            self.gauss_width
            + np.ceil(SCATTER_TAIL * max(self._tail_tau, 0))
            + (1 if np.any(self.dispersion_fractions > 0) else 0)
        )
        self.time_indices = np.arange(0, self.pulse_width)
        if self.tau > 0:
            self.pulse_time_profile = exgauss_sample_average(
                self.time_indices,
                mu=4 * sigma_time_samples,
                sig=sigma_time_samples,
                tau=self._tail_tau,
            )
            self.pulse_time_profile /= self.pulse_time_profile.max()
        else:
            self.pulse_time_profile = gaussian_sample_average(
                self.time_indices, mu=4 * sigma_time_samples, sig=sigma_time_samples
            )
        # offset_to_pulse_max = pulse_time_profile.argmax()

        channel_bw, freq_coords = frequency_coordinates(self.chan_freqs)
        sigma_freq_samples = self.sigma_freq / channel_bw
        freq_center_index = (self.center_freq - self.chan_freqs.min()) / channel_bw
        self.nchans = self.chan_freqs.size
        self.chan_indices = np.arange(0, self.nchans)
        self.pulse_freq_profile = gaussian_sample_average(
            freq_coords,
            mu=freq_center_index,
            sig=sigma_freq_samples,
        )
        if self.spectral_index_alpha != 0:
            self.pulse_freq_profile *= spectral_index(
                chan_freqs=self.chan_freqs,
                freq_ref=self.center_freq,
                spectral_index_alpha=self.spectral_index_alpha,
            )
        if self.nscint != 0:
            self.pulse_freq_profile *= scintillation(
                chan_freqs=self.chan_freqs,
                freq_ref=self.center_freq,
                nscint=self.nscint,
                phi=self.phi,
            )
        if self.bandpass is not None:
            self.pulse_freq_profile *= self.bandpass

    @property
    def pulse_pdf(self) -> np.ndarray:
        """
        The pulse before whole-sample dispersion shifts: time along axis 0,
        one column per channel.

        It is the time profile times the frequency profile, except that each
        channel's time profile is delayed by the fraction of a sample in its
        dispersion delay, so the sampled pulse arrives at the exact delay.
        """
        times = self.time_indices[:, None].astype(float)
        centres = 4 * self._sigma_time_samples + self.dispersion_fractions[None, :]
        if self.tau > 0:
            # one tail for every channel: the one at the middle channel
            time_profiles = exgauss_sample_average(
                times, mu=centres, sig=self._sigma_time_samples, tau=self._tail_tau
            )
            time_profiles /= time_profiles.max()
        else:
            time_profiles = gaussian_sample_average(
                times, mu=centres, sig=self._sigma_time_samples
            )
        return time_profiles * self.pulse_freq_profile[None, :]

    def sample_pulse(
        self,
        nsamp: int,
        dtype: type = np.uint32,
        rng: Union[np.random.Generator, int, None] = None,
    ) -> np.ndarray:
        """
        Sample the pulse with `nsamp` samples.

        Args:
            nsamp: Number of samples in the pulse.

            dtype: Data type of the pulse (Optional).

            rng: Random number generator: a numpy Generator, or a seed for
                 one (Optional). None uses numpy's global random state.

        Returns:
            2D ndarray with the dispersed pulse. Each channel arrives at its
            exact dispersion delay after the highest frequency, to a fraction
            of a sample, in either channel order.
        """
        logging.debug("Calculating %i locations.", nsamp)
        return _sample_dispersed(
            self.pulse_pdf, self.dispersion_shifts, nsamp, dtype, rng=rng
        )

    def expected_pulse(self, energy: float = 1.0) -> np.ndarray:
        """
        The dispersed pulse without photon noise: what sample_pulse(energy)
        gives on average, with the same shape.

        Use it to inject a pulse of known shape (scaled to a target S/N, say)
        or as the noise-free truth for a sampled one.

        Args:
            energy: Total of the returned pulse (Optional).

        Returns:
            2D float ndarray with the dispersed pulse, summing to energy.
        """
        return _expected_dispersed(self.pulse_pdf, self.dispersion_shifts, energy)


@dataclass
class TwoDimensionalPulse:
    """
    Create a pulse from a 2D pulse Probability Distribution Function (PDF).

    Args:
        pulse_pdf: The 2D array containing pulse the pulse profile at
                    0 DM.

        chan_freq: Array of channel frequencies [MHz].

        tsamp: sampling time of dynamic spectra [second].

        dm: Dispersion Measure [pc/cm^3].

    Note:
        Dispersion delays are rounded to whole samples here: the pdf is given
        on the sample grid, and moving it by a fraction of a sample would
        smooth it (linear interpolation adds up to 1/4 sample**2 of variance)
        or ring (Fourier shifts). SimpleGaussPulse and GaussPulse build their
        profiles analytically and place each channel at its exact delay.
    """

    pulse_pdf: np.ndarray
    chan_freqs: np.ndarray
    tsamp: float
    dm: float

    def __post_init__(self):
        self.pulse_width = len(self.pulse_pdf)
        self.nchans = self.chan_freqs.size
        self.dispersion_shifts, self.dispersion_fractions = _split_delays(
            self.dm, self.chan_freqs, self.tsamp, exact=False
        )

    @property
    def pulse_center(self) -> int:
        """
        The location of the pulse maximum in time samples.

        Args:
            None

        Returns:
            Argument of pulse center.
        """
        return self.pulse_pdf.mean(axis=1).argmax()

    @functools.cached_property
    def optimal_boxcar_width(self) -> np.int64:
        """
        Find the optimal boxcar width.

        Args:
            None

        Returns:
            S/N Optimizing boxcar width.
        """
        boxcar_widths = np.arange(1, self.pulse_width)
        return optimal_boxcar_width(
            time_profile=self.pulse_pdf.mean(axis=1), boxcar_widths=boxcar_widths
        )

    def sample_pulse(
        self,
        nsamp: int,
        dtype: type = np.uint32,
        rng: Union[np.random.Generator, int, None] = None,
    ) -> np.ndarray:
        """
        Sample the pulse with `nsamp` samples.

        Args:
            nsamp: Number of samples in the pulse.

            dtype: Data type of the pulse (Optional).

            rng: Random number generator: a numpy Generator, or a seed for
                 one (Optional). None uses numpy's global random state.

        Returns:
            2D ndarray with the dispersed pulse, each channel delayed by its
            dispersion delay after the highest frequency, rounded to a whole
            sample (see the class note).
        """
        logging.debug("Calculating %i locations.", nsamp)
        return _sample_dispersed(
            self.pulse_pdf, self.dispersion_shifts, nsamp, dtype, rng=rng
        )

    def expected_pulse(self, energy: float = 1.0) -> np.ndarray:
        """
        The dispersed pulse without photon noise: what sample_pulse(energy)
        gives on average, with the same shape.

        Use it to inject a pulse of known shape (scaled to a target S/N, say)
        or as the noise-free truth for a sampled one.

        Args:
            energy: Total of the returned pulse (Optional).

        Returns:
            2D float ndarray with the dispersed pulse, summing to energy.
        """
        return _expected_dispersed(self.pulse_pdf, self.dispersion_shifts, energy)


@dataclass
class GaussPulse:
    """
    Class to create a pulse from a 2D Gaussian.


    The PDF is created ith the object.
    To sample use sample_pulse(nsamps).

    Args:
        relative_intensities: The relative intensities of the
                               pule components.

        sigma_time: time sigma [second].

        sigma_freq: Frequency Sigma [MHz].

        chan_freq: Array of channel frequencies [MHz].

        tsamp: Sampling time of dynamic spectra [second].

        pulse_theta: Angle of pulse components.

        nsamp: Number of samples to add.

        dm: Dispersion Measure [pc/cm^3].

        tau: Scattering time [samples] at tau_ref_freq. For a scattering
             time t in seconds, tau = t / tsamp. Each channel gets an
             exponential tail with
             tau * (frequency / tau_ref_freq)**scatter_index.

        tsamp: Sampling time of dynamic spectra in second.

        spectra_index_alpha: Spectral index power around center_freq.

        nscint: Number of frequency scintills.

        phi: Phase of frequency scintillation.

        bandpass: Scale frequency structure with bandpass if
                  not None (Optional).

        dm_interchan_smear: Intra-channel DM smearing: each channel's profile
                            is convolved with a unit-area boxcar as wide as
                            the dispersion delay across the channel, not
                            rounded to whole samples (Optional).

        tau_ref_freq: Frequency at which the scattering time is tau [MHz]
                      (Optional). Default: the middle channel's frequency,
                      chan_freqs[nchans // 2], which depends on the number
                      and order of the channels. Give it (1000 for the usual
                      tau at 1 GHz) to make tau independent of the channels.

        scatter_index: Power of frequency the scattering time scales with
                       (Optional). -4 by default; -4.4 for Kolmogorov
                       turbulence.
    """

    relative_intensities: Union[Sequence, float]
    sigma_times: Union[Sequence, float]
    sigma_freqs: Union[Sequence, float]
    center_freqs: Union[Sequence, float]
    pulse_thetas: Union[Sequence, float]
    offsets: Union[Sequence, float]
    dm: float
    tau: float
    chan_freqs: np.ndarray
    tsamp: float
    spectral_index_alpha: float
    nscint: int
    phi: float
    bandpass: Union[np.ndarray, None] = None
    dm_interchan_smear: bool = False
    tau_ref_freq: Union[float, None] = None
    scatter_index: float = SCATTER_INDEX

    def __post_init__(self):
        """
        Convert sequencies to ndarrays

        Create the pulse when the object is created.
        """
        self.relative_intensities = np.array(self.relative_intensities, ndmin=1)
        self.sigma_times = np.array(self.sigma_times, ndmin=1)
        self.sigma_freqs = np.array(self.sigma_freqs, ndmin=1)
        self.center_freqs = np.array(self.center_freqs, ndmin=1)
        self.pulse_thetas = np.array(self.pulse_thetas, ndmin=1)
        self.offsets = np.array(self.offsets, ndmin=1)

        # set will be unique
        lengths_set = {
            self.relative_intensities.size,
            self.sigma_times.size,
            self.sigma_freqs.size,
            self.center_freqs.size,
            self.pulse_thetas.size,
            self.offsets.size,
        }

        if len(lengths_set) > 1:
            raise ValueError("Didn't provide info for all of the pulses")

        self.create_pulse()

    @property
    def pulse_center(self) -> int:
        """
        The location of the pulse maximum in time samples.

        Args:
            None

        Returns:
            Index of pulse maximum.
        """
        return self.pulse_pdf.mean(axis=1).argmax()

    @functools.cached_property
    def optimal_boxcar_width(self) -> np.int64:
        """
        Find the optimal boxcar width.

        Args:
            None

        Returns:
            Optimal Boxcar width in number of samples.
        """
        boxcar_widths = np.arange(1, self.pulse_width)
        return optimal_boxcar_width(
            time_profile=self.pulse_pdf.mean(axis=1), boxcar_widths=boxcar_widths
        )

    def create_pulse(self) -> None:
        """
        Create the pulse.
        """
        logging.debug("Creating pulse profile.")

        # widths, centres and offsets are not rounded to whole samples or
        # channels: each component is averaged over each time sample instead
        channel_bw, chan_indices = frequency_coordinates(self.chan_freqs)
        sigmas_freq_samples = self.sigma_freqs / channel_bw

        freq_center_indices = (self.center_freqs - self.chan_freqs.min()) / channel_bw
        self.nchans = self.chan_freqs.size

        if self.dm_interchan_smear:
            # each channel's smearing [samples], not rounded: it is built into
            # the profile, so smearing under a sample is kept too
            self.dm_smear_samples = (
                calculate.calculate_dm_widths(self.dm, channel_bw, self.chan_freqs)
                / self.tsamp
            )
        else:
            self.dm_smear_samples = np.zeros(self.chan_freqs.size)
        # half the boxcar reaches each side of the pulse
        smear_half = np.ceil(self.dm_smear_samples.max() / 2)

        ref_freq = _scattering_reference(self.chan_freqs, self.tau_ref_freq)
        # each channel's scattering time [samples]
        tau_nu = (
            scattering_times(self.chan_freqs, ref_freq, self.tau, self.scatter_index)
            if self.tau > 0
            else np.zeros(self.chan_freqs.size)
        )
        tau_max = tau_nu.max()
        sigmas_time_samples = self.sigma_times / self.tsamp
        _check_widths(sigmas_time_samples, sigmas_freq_samples)
        self.offsets = self.offsets / self.tsamp
        # each channel's dispersion delay: whole samples, applied when sampling,
        # and the fraction of a sample, carried by the pulse profile
        self.dispersion_shifts, self.dispersion_fractions = _split_delays(
            self.dm, self.chan_freqs, self.tsamp
        )
        gauss_widths = 8 * sigmas_time_samples
        # a tilted component spreads in time across the band: find where each
        # one starts and ends, so none is cut off at either end of the window
        extents = np.array(
            [
                _tilted_time_extent(
                    chan_indices.min(),
                    chan_indices.max(),
                    freq_center_indices[j],
                    sigmas_freq_samples[j],
                    sigmas_time_samples[j],
                    self.pulse_thetas[j],
                )
                for j in range(self.relative_intensities.size)
            ]
        )
        # the first component's centre, from the window start (4 sigma unless a
        # tilted component would start before the window)
        self._time_origin = (
            max(gauss_widths[0] / 2, np.max(-extents[:, 0] - self.offsets)) + smear_half
        )
        fraction_sample = 1 if np.any(self.dispersion_fractions > 0) else 0
        needed = (
            np.max(self._time_origin + self.offsets + extents[:, 1])
            + SCATTER_TAIL * tau_max
            + smear_half
        )
        # the previous length, kept as a minimum so untilted pulses keep it
        # (apart from the scattering tail, now SCATTER_TAIL tau long)
        previous = np.ceil(
            gauss_widths[0]
            + gauss_widths[-1]
            + self.offsets.sum()
            + SCATTER_TAIL * tau_max
            + 3 * (np.sin(self.pulse_thetas) * sigmas_freq_samples).argmax()
            + 2 * smear_half
        )
        self.pulse_width = int(max(previous, np.ceil(needed))) + 1 + fraction_sample
        time_indices = np.arange(0, self.pulse_width)
        chan_indices, time_indices = np.meshgrid(chan_indices, time_indices)

        self.pulse_pdf = np.zeros((self.pulse_width, self.nchans))
        for j in range(self.relative_intensities.size):
            logging.debug("Adding pulse #%i", j)
            self.pulse_pdf += self.relative_intensities[
                j
            ] * skewed_gauss_sample_average(
                x=chan_indices,
                y=time_indices,
                x_mu=freq_center_indices[j],
                y_mu=self.offsets[j]
                + self._time_origin
                + self.dispersion_fractions[None, :],
                x_sig=sigmas_freq_samples[j],
                y_sig=sigmas_time_samples[j],
                theta=self.pulse_thetas[j],
                smear=self.dm_smear_samples[None, :],
                tau=tau_nu[None, :],
            )
        if self.tau > 0:
            self.pulse_pdf /= self.pulse_pdf.max()

        if self.nscint != 0:
            self.pulse_pdf *= scintillation(
                chan_freqs=self.chan_freqs,
                freq_ref=np.median(self.center_freqs),
                nscint=self.nscint,
                phi=self.phi,
            )

        if self.spectral_index_alpha != 0:
            self.pulse_pdf *= spectral_index(
                chan_freqs=self.chan_freqs,
                freq_ref=np.median(self.center_freqs),
                spectral_index_alpha=self.spectral_index_alpha,
            )

        if self.bandpass is not None:
            self.pulse_pdf *= self.bandpass

    def sample_pulse(
        self,
        nsamp: int,
        dtype: type = np.uint32,
        rng: Union[np.random.Generator, int, None] = None,
    ) -> np.ndarray:
        """
        Sample the pulse with `nsamp` samples.

        Args:
            nsamp: Number of samples in the pulse.

            dtype: Data type of the pulse.

            rng: Random number generator: a numpy Generator, or a seed for
                 one (Optional). None uses numpy's global random state.

        Returns:
            2D ndarray with the dispersed pulse. Each channel arrives at its
            exact dispersion delay after the highest frequency, to a fraction
            of a sample, in either channel order.
        """
        logging.debug("Calculating %i locations.", nsamp)
        return _sample_dispersed(
            self.pulse_pdf, self.dispersion_shifts, nsamp, dtype, rng=rng
        )

    def expected_pulse(self, energy: float = 1.0) -> np.ndarray:
        """
        The dispersed pulse without photon noise: what sample_pulse(energy)
        gives on average, with the same shape.

        Use it to inject a pulse of known shape (scaled to a target S/N, say)
        or as the noise-free truth for a sampled one.

        Args:
            energy: Total of the returned pulse (Optional).

        Returns:
            2D float ndarray with the dispersed pulse, summing to energy.
        """
        return _expected_dispersed(self.pulse_pdf, self.dispersion_shifts, energy)


def filter_weights(
    dynamic_spectra: np.ndarray,
    metric: Callable = np.median,
    bandpass_smooth_length: int = 50,
    cut_sigma: float = 2 / 3,
    smooth_sigma: int = 30,
) -> np.ndarray:
    """
    Makes weights based on low values of some meteric.
    This is designed to ignore bandpass filters or tapers
    at the end of the bandpass.

    Args:
        dynamic_spectra: 2D dynamic spectra with time on the
                          vertical axis.

        metric: The statistic to sample (Optional).

        bandpass_smooth_length: length of the median filter to
                                smooth the bandpass (Optional).

        sigma_cut: Cut values below (standard deviation)*(sigma cut)
                   (Optional).

        smooth_sigma: Gaussian filter smoothing sigma. If =0, return
                      the mask where True=good channels (Optional).

    Returns:
        Bandpass weights for sections of spectra with low values.
        0 where the value is below the threshold and 1 elsewhere,
        with a Gaussian taper.
    """
    bandpass = metric(dynamic_spectra, axis=0)
    bandpass_std = stats.median_abs_deviation(bandpass, scale="normal")
    threshold = bandpass_std * cut_sigma
    if bandpass_smooth_length > 1:
        bandpass = median_fitter(bandpass, chans_per_fit=bandpass_smooth_length)
    mask = bandpass > threshold

    if smooth_sigma > 0:
        return ndimage.gaussian_filter1d((mask).astype(float), sigma=smooth_sigma)
    return mask


def dynamic_from_statistics(
    medians: np.ndarray,
    stds: np.ndarray,
    dtype: np.dtype,
    nsamps: int = 2**16,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Make a dynamic spectra from statistics.

    Args:
        medians: Bandpass medians.

        stds: Standard deviation of the bandpass.

        dtype: data type of fake file.

        nsamps: Number of time samples (Optional).

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        2D array of randim numbers with the specified characteristics.
    """
    nchans = medians.shape[0]
    clone = calculate.get_rng(rng).normal(size=nchans * nsamps)
    clone = clone.reshape(nsamps, nchans)
    clone *= stds
    clone += medians
    return to_dtype(clone, dtype=dtype)


def clone_spectra(
    dynamic_spectra: np.ndarray,
    median_filter_length: int = 0,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Clone a section of dynamic spectra using Gaussian random numbers.

    Args:
        dynamic_spectra: 2D array of dynamic spectra.

        median_filter_lenght: Run the standard devaitions and medians
                              through a filter with this lenght (Optional).

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        Dynamic spectra that has simlar statstics as the given dynamic
        spectra.
    """
    dtype = dynamic_spectra.dtype
    nsamps, _ = dynamic_spectra.shape
    stds, medians = median_abs_deviation_med(dynamic_spectra, axis=0, scale="normal")

    if median_filter_length > 0:
        stds = median_fitter(stds, chans_per_fit=median_filter_length)
        medians = median_fitter(medians, chans_per_fit=median_filter_length)
    return dynamic_from_statistics(
        medians=medians, stds=stds, dtype=dtype, nsamps=nsamps, rng=rng
    )
