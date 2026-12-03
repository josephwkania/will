#!/usr/bin/env python3
"""
Math functions.
"""

import logging
import operator
import warnings
from dataclasses import dataclass
from functools import partial
from typing import Callable, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from jess.calculators import accumulate, to_dtype
from jess.dispersion import dedisperse, delay_lost
from rich.progress import track
from scipy import interpolate, optimize, signal, stats
from scipy.interpolate import CubicSpline
from your import Your


# pylint: disable=invalid-name
def std_min_func(sigma: float, mu: float, std: float) -> float:
    """
    The zeros of this function are the log normal sigma that will
    have standard deviation `std`

    Args:
        sigma: lognormal sigma.

        mu: lognormal mu.

        std: The desired standard deviation.

    Returns:
        Desired variance - Actual variance(sigma, mu).
    """
    return std**2 - (np.exp(sigma**2) - 1) * np.exp(2 * mu + sigma**2)


def log_normal_from_stats(
    median: float,
    std: float,
    size: int,
    rng: Union[np.random.Generator, int, None] = None,
) -> np.ndarray:
    """
    Make a lognormal distribution that has has a given median
    and standard deviation.

    Args:
        median: median of resulting distribution.

        std: Standard deviation of returned samples.

        rng: Random number generator: a numpy Generator, or a seed for one.
             None (default) uses numpy's global random state, as before.

    Returns:
        `size` numbers from the sampled from lognormal distribution.
    """
    mu = np.log(median)
    sigma_guess = np.sqrt(mu - 0.5 * np.log(std**2))
    if sigma_guess == 0:
        sigma_guess = 0.01
    logging.debug("sigma_guess=%.2f", sigma_guess)

    # if the fitting does not converge,something went wrong
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sigma = optimize.fsolve(std_min_func, sigma_guess, args=(mu, std))[0]
    logging.debug("mu=%.2f, sigma=%.2f", mu, sigma)
    normal_random = get_rng(rng).normal(size=size)
    return np.exp(mu + sigma * normal_random)


def quicksort(
    array: np.ndarray,
    left: int = None,
    right: int = None,
    sort_fraction: float = 1.0,
    sort_ascend: bool = True,
) -> None:
    """
    Quicksort in place.

    Args:
        array: Array to be sorted.

        left: Left most element of sort (Optional).

        right: Right most element of sort (Optional).

        sort_fraction: The fraction of the array to
                       stop sorting, default is to sort
                        entire array (Optional).

        sort_ascend: Sort increasing (Optional).

    Returns:
        None: Sort in place (Optional).
    """
    if left is None:
        left = 0
    if right is None:
        right = len(array) - 1

    if left >= sort_fraction * right:
        return

    pivot = array[right]
    divider = left

    if sort_ascend:
        compare = operator.lt
    else:
        compare = operator.gt

    for j in range(left, right):
        if compare(array[j], pivot):
            array[divider], array[j] = array[j], array[divider]
            divider += 1

    array[divider], array[right] = array[right], array[divider]
    pivot_idx = divider

    quicksort(
        array, left, pivot_idx - 1, sort_fraction=sort_fraction, sort_ascend=sort_ascend
    )
    quicksort(
        array,
        pivot_idx + 1,
        right,
        sort_fraction=sort_fraction,
        sort_ascend=sort_ascend,
    )


def sort_subarrays(
    array: np.ndarray, num_subarrays: int, sort_fraction: float = 1
) -> np.ndarray:
    """
    Sort subband of array. Flips the sorts back and forth to get a sine wave
    type shape.

    Args:
        array: Array to sort.

        num_subarrays: Number of subarrays to sort.

        sort_fraction: The fraction of the subarray to
                       stop sorting, default is to sort
                       the entire array (Optional).

    Returns:
        Subarray sorted (also is sorted in place).
    """
    splits = np.array_split(array, num_subarrays)
    for j, split in enumerate(splits):
        is_even = j % 2 == 0
        quicksort(split, sort_ascend=is_even, sort_fraction=sort_fraction)
    return array


def get_rng(
    rng: Union[np.random.Generator, int, None] = None,
) -> Union[np.random.Generator, "np.random"]:
    """
    The random number source for will's functions.

    Args:
        rng: A numpy Generator (returned as is), a seed for a new one, or None
             for numpy's global random state (np.random), as will always used.

    Returns:
        An object with uniform() and normal(): a Generator, or np.random.
    """
    if rng is None:
        return np.random
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def calculate_dm_widths(
    dm: float, channel_width: float, chan_freqs: np.ndarray
) -> np.ndarray:
    """
    Calculate the intra-channel DM smearing: the difference between the
    dispersion delays at the bottom and the top edge of each channel.

    To first order this is 8.3 us * DM * channel_width * (chan_freqs / 1 GHz)**-3,
    Burke-Spolaor & Bannister 2018 (https://arxiv.org/pdf/1407.0400.pdf)
    Eqn 2. The difference is taken exactly, with the same dispersion constant
    as `dispersion_delays_samples`.

    Args:
        dm: The Dispersion Measure [pc/cm^3].

        channel_width: The channel width [MHz].

        chan_freqs: The channel frequencies [MHz].

    Returns:
        Intra-channel dm smearing in seconds.
    """
    half = np.abs(channel_width) / 2
    freqs = np.asarray(chan_freqs, dtype=float)
    return 4148808.0 / 1000 * dm * ((freqs - half) ** -2 - (freqs + half) ** -2)


def dispersion_delays_samples(
    dm: float, chan_freqs: np.ndarray, tsamp: float
) -> np.ndarray:
    """
    Exact dispersion delay of each channel after the highest frequency.

    Not rounded, unlike jess.dispersion.dedisperse, which shifts by whole
    samples, and measured from the highest frequency whatever the channel
    order (jess measures from chan_freqs[0]).

    Args:
        dm: Dispersion Measure [pc/cm^3].

        chan_freqs: Channel frequencies [MHz], in either order.

        tsamp: Sampling time [second].

    Returns:
        Delay of each channel [samples], zero at the highest frequency.
    """
    freqs = np.asarray(chan_freqs, dtype=float)
    # same constant as jess.dispersion (4148808 / 1000 s MHz^2 cm^3 / pc)
    return 4148808.0 / 1000 * dm * (freqs**-2 - freqs.max() ** -2) / tsamp


def shift_channels(
    array: np.ndarray, shifts: np.ndarray, dtype: Union[type, None] = None
) -> np.ndarray:
    """
    Delay each channel by a whole number of samples, padding with zeros.

    Args:
        array: Pulse with time along axis 0 and one column per channel.

        shifts: Non-negative whole-sample delay of each channel.

        dtype: Data type of the result (Optional, default that of array).

    Returns:
        Array len(array) + max(shifts) samples long, channel i starting
        shifts[i] samples later. Nothing wraps around.
    """
    shifts = np.asarray(shifts)
    if shifts.size != array.shape[1]:
        raise ValueError(f"{shifts.size} shifts for {array.shape[1]} channels")
    if np.any(shifts < 0) or np.any(shifts != np.round(shifts)):
        raise ValueError("Shifts must be non-negative whole numbers of samples")
    shifts = shifts.astype(np.int64)
    num_times = array.shape[0]
    shifted = np.zeros(
        (num_times + shifts.max(), array.shape[1]), dtype=dtype or array.dtype
    )
    for ichan, shift in enumerate(shifts):
        shifted[shift : shift + num_times, ichan] = array[:, ichan]
    return shifted


def calculate_dm_boxcar_widths(
    dm: float,
    sampling_time: float,
    chan_freqs: np.ndarray,
) -> np.ndarray:
    """
    This calculates the boxcar widths in samples that correspond to the
    inter-channel dispersion delays in seconds. If delay is less than
    than the sample time of one, return a boxcar width of one.

     Args:
        dm: Dispersion Measure [pc/cm^3].

        sampling_time: Sampling time of data [second].

        chan_freqs: The channel frequencies [MHz].

     Returns:
         Array with boxcar lengths in samples.
    """
    channel_width = np.abs(chan_freqs[1] - chan_freqs[0])
    dm_widths_sec = calculate_dm_widths(dm, channel_width, chan_freqs)
    dm_widths_samples = np.around(dm_widths_sec / sampling_time).astype(int)
    dm_widths_samples[1 > dm_widths_samples] = 1
    return dm_widths_samples


def generate_boxcar_array(
    boxcar_lengths: np.ndarray,
    normalization_func: Callable = np.sqrt,
    return_max: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, int]]:
    """
    Make a 2D array of boxcars for the given boxcar_lengths.

    Args:
        boxcar_lengths: Array of boxcar lengths.

        normalization_func: Function to normalize the boxcar, default
                            is to use sqrt (Optional).

        return_max: Return max boxcar length (Optional).

    Returns:
        Array of boxcars, with the boxcars stacked horizontally.
        (Optional) max boxcar length
    """
    max_boxcar = boxcar_lengths.max()
    boxcars = np.zeros((max_boxcar, len(boxcar_lengths)))
    for j, boxcar_length in enumerate(boxcar_lengths):
        offset = (max_boxcar - boxcar_length) // 2
        boxcars[offset : offset + boxcar_length, j] = 1 / normalization_func(
            boxcar_length
        )
    if return_max:
        return boxcars, max_boxcar
    return boxcars


def convolve_multi_boxcar(profile: np.ndarray, boxcar_array: np.ndarray) -> np.ndarray:
    """
    Convolve an profile array with an array that contains multiple boxcars.

    Args:
        profile: 1D or 2D array that contains the profile. For 1D array,
                 will be convolved with all boxcars. If 2D, time should
                 be on the vertical axis and number of profiles and
                 boxcars should match.

        boxcar_array: Array containing boxcars, boxcars should be stacked along
                      axis=1, see `generate_boxcar_array`.

    Returns:
        Profile convolved with the boxcar_array.
    """
    max_boxcar, num_boxcar = boxcar_array.shape
    if profile.ndim == 1:
        num_profiles = len(profile)
        logging.debug(
            "1D profile given, broadcasting to (%i, %i).", num_profiles, num_boxcar
        )
        profile = np.broadcast_to(profile[:, None], (num_profiles, num_boxcar))
    elif profile.ndim > 2:
        raise NotImplementedError(f"Cannot convolve {profile.ndim} dimension array.")
    convolved_profile = signal.fftconvolve(
        boxcar_array,
        profile,
        "full",
        axes=0,
    )
    return convolved_profile[max_boxcar // 2 - 1 : -max_boxcar // 2]


def boxcar_convolved(time_profile: np.ndarray, boxcar_widths: np.ndarray) -> np.ndarray:
    """
    Calculate the pulse profile convolved with a boxcar width.

    Args:
        time_profile: Time profile of the pulse (Optional).

        boxcar_widths: Array of boxcar widths (Optional).

    Returns:
        Pulse profile convolved with a boxcar.
    """
    boxcar_widths = np.array(boxcar_widths, ndmin=1)
    powers = np.zeros(boxcar_widths.shape, dtype=np.float64)
    for j, width in enumerate(boxcar_widths):
        if width > 1:
            window = signal.windows.boxcar(width) / np.sqrt(width)
            convolved_profile = signal.fftconvolve(window, time_profile, "full")
            convolved_profile = convolved_profile[width // 2 - 1 : -width // 2]
        else:
            convolved_profile = time_profile
        powers[j] = convolved_profile.max()
    return powers


def median_line_detrend(array: np.ndarray, num_sample: int) -> np.ndarray:
    """
    Detrend an array by finding medians of sections and fitting a line
    to these medians, then subtracting this line.

    Args:
        array: Array to detrend.

        num_samples: Number of samples per median block.

    Return:
        Array with trend subtracted.

    Inspired by 'Advanced Architectures for Astrophysical Supercomputing',
    section 4.2.3
    """
    len_array = len(array)
    num_medians = np.ceil(len_array / num_sample).astype(int)
    desired_length = num_medians * num_sample
    to_length = desired_length - len_array

    if to_length > 0:
        half_length = to_length / 2
        correct_array = np.pad(
            array,
            (np.floor(half_length).astype(int), np.ceil(half_length).astype(int)),
            mode="reflect",
        )
    else:
        correct_array = array

    reshaped_array = correct_array.reshape(num_medians, -1)
    medians = np.median(reshaped_array, axis=1)

    offset = np.around(len_array / (2 * num_medians))
    middles = np.linspace(offset, len_array - offset, num_medians, dtype=int)
    interp_func = interpolate.interp1d(
        middles, medians, fill_value="extrapolate", kind="linear"
    )

    full_samples = np.linspace(0, len_array, len_array, dtype=int)
    return array - interp_func(full_samples)


def calculate_noises_multi(
    time_series: np.ndarray,
    boxcar_array: np.ndarray,
    max_boxcar: int,
    smoothing_factor: int = 4,
    scale_func: Callable = partial(stats.median_abs_deviation, scale="normal"),
) -> np.ndarray:
    """
    Calculate the noise level of a time series over a set
    of boxcars. Detrend the time series using median_line_detrend.
    Convolve the detrened time series with the boxcar array,
    Then use `scale_func` to calculate the noise level.

    Args:
        time_series: The dedispersed time series.

        box_car_length: Length of the boxcars.

        sigma: Return pulses with significance above
                this

        smoothing_factor: Detrend blocks are
                          smoothing_factor*box_car_length long (Optional).

        scale_func: The function used to calculate the measure of scale.
                    must accept `axis=0` argument (Optional).

    Returns:
        Measures of scale for each boxcar in `boxcar array`.
    """

    flattened_times_series = median_line_detrend(
        time_series, max_boxcar * smoothing_factor
    )
    convolved_profiles = convolve_multi_boxcar(
        flattened_times_series, boxcar_array=boxcar_array
    )
    stds = scale_func(convolved_profiles, axis=0)
    return stds


@dataclass
class NoiseInfoResult:
    """
    The noise levels for a file.

    Args:
        noise_levels: The noise level at each location (row) and
                      each boxcar, column.

        boxcar_lengths: Length of the boxcars.

        num_chans: Number of channels.
    """

    noise_levels: np.ndarray
    boxcars_lengths: np.ndarray
    num_chans: int

    @property
    def mean_noise_levels(self):
        """
        The mean noise levels across the file.

        Args:
            None.

        Returns:
            Average noise level in the file.
        """
        return self.noise_levels.mean(axis=0)

    @property
    def median_noise_levels(self):
        """
        The median noise levels across the file.

        Args:
            None.

        Returns:
            Median noise level across the file.
        """
        return np.median(self.noise_levels, axis=0)

    def plot_noise(self):
        """
        Plot the mean noise levels for a file.
        """
        plt.plot(self.boxcars_lengths, self.mean_noise_levels, label="Mean")
        plt.plot(self.boxcars_lengths, self.median_noise_levels, label="Median")
        plt.xlabel("Boxcar Lengths [Samples]", size=25)
        plt.ylabel("Noise Level", size=25)
        plt.tick_params(axis="both", which="both", labelsize=15)
        plt.tick_params(width=5)
        plt.legend(prop={"size": 15})
        plt.title("Noise Levels", size=30)
        plt.show()

    @property
    def mean_onesigma_boxcar_volume(self):
        """
        The mean volume of a one sigma boxcar.
        """
        return self.num_chans * self.boxcars_lengths * self.mean_noise_levels


def noise_info(
    file_path: str,
    dm: float,
    boxcar_lengths: np.ndarray,
    num_locations: int = 16,
    num_samples: int = 2**14,
    chan_mask: Union[np.ndarray, None] = None,
):
    """
    Get noise levels for a file and set of boxcar lengths. This is done by
    selecting `num_locations` evenly spaced throughout the file. `num_samples` are
    extracted from each of these locations. If a Dispersion Measure is given, The
    the data is dedispersed to that DM. If a channel mask is provided, these channels
    are not included in the time series. The resulting time series are detrended by
    calculating medians of blocks 4 times the largest boxcar size, and
    interpolating a linear fit between these points. The detrened time series are
    convolved with boxcars of the given length. The noise is then calculated my MAD.

    Args:
        file_path: String that is the path to a file.

        dm: Dispersion Measure [pc/cm^3].

        boxcar_lengths: Numpy array of boxcar lengths to consider.

        num_locations: Number of locations in the file to consider (Optional).

        num_samples: Number of sample to consider, must be 4 times the
                     largest boxcar (Optional).

        chan_mask: Mask these channels if given. True=value to mask (Optional).

    Returns:
        NoiseInfoResult
    """
    yr_obj = Your(file_path)
    samples_lost = delay_lost(
        dm=dm,
        chan_freqs=yr_obj.chan_freqs,
        tsamp=yr_obj.your_header.tsamp,
    )
    if num_samples * num_locations > yr_obj.your_header.nspectra:
        raise ValueError("Too many or too long Boxcars.")
    start_locations = np.linspace(
        0, yr_obj.your_header.nspectra - num_samples - samples_lost, num_locations
    )
    nsamp = num_samples + samples_lost
    boxcar_array, max_boxcar = generate_boxcar_array(
        boxcar_lengths, return_max=True, normalization_func=lambda x: x
    )
    if 4 * max_boxcar > num_samples:
        raise ValueError(f"{4*max_boxcar=} is larger than {num_samples=}")

    noises = np.zeros((num_locations, len(boxcar_lengths)))
    for j, location in enumerate(
        track(
            start_locations,
            description="Processing Noises",
            transient=True,
            refresh_per_second=1,
        )
    ):
        dynamic_spectra = yr_obj.get_data(location, nsamp)
        if dm > 0:
            dynamic_spectra_dispered = dedisperse(
                dynamic_spectra,
                dm=dm,
                tsamp=yr_obj.your_header.tsamp,
                chan_freqs=yr_obj.chan_freqs,
            )
            # cut the rolled part
            dynamic_spectra = dynamic_spectra_dispered[:-samples_lost]
        if chan_mask is not None:
            dynamic_spectra = dynamic_spectra[:, ~chan_mask]

        time_series = dynamic_spectra.mean(axis=1)
        noises[j] = calculate_noises_multi(
            time_series=time_series, boxcar_array=boxcar_array, max_boxcar=max_boxcar
        )
    return NoiseInfoResult(noises, boxcar_lengths, yr_obj.your_header.nchans)


def interp_frequecies(your_object: Your, factor: int) -> np.array:
    """
    Interperate channel frequencies to higher resolution.
    Done so that `your_obj.chan_freqs = freqs.reshape(-1, factor).mean(axis=1)`

    Args:
        your_object: The Your object of the original file.

        factor: The frequency upscaling factor.

    Returns:
        Channel frequencies interpolated by `factor`.
    """
    if not ((factor & (factor - 1) == 0) and factor > 0):
        raise ValueError("factor must be a positive power of two!")
    new_foff = your_object.native_foff / factor

    new_fch1 = your_object.fch1 - (factor - 1) / 2 * new_foff
    logging.debug("New foff is %f, new fch1 is %f", new_foff, new_fch1)
    return new_fch1 + np.arange(your_object.native_nchans * factor) * new_foff


def cubic_inter_weights(nchans: int, weights: np.array, factor: int) -> np.array:
    """
    Cubic Interpolate the filter weights, used when upscaling the frequency.

    Args:
        nchans: Number of chans of orginal data.

        weights: The channel weights at the original resolution.

        factor: The frequency upscaling factor:

    Returns:
        Upscaled channel weights.
    """
    cs = CubicSpline(np.arange(nchans), weights)
    return cs(np.arange(nchans * factor) / factor)


def rescale_pulse(
    pulse: np.ndarray, time_factor: Union[None, int], freq_factor: Union[None, int]
) -> np.ndarray:
    """
    Rescales the pulse by `time_factor` in time and `freq_factor` in frequency.
    If pulse is not divisble along the respective axis, the pulse will be padded
    with edge values.

    Args:
        time_factor: The factor to scrunch in time.

        freq_factor: The factor to scrunch in frequency.

    Returns:
        The pulse reduced by factor `time_factor` and `freq_factor`.
    """
    if time_factor is not None and time_factor > 1:
        pulse = accumulate(pulse, axis=0, factor=time_factor, pad="edge")
    if freq_factor is not None and freq_factor > 1:
        pulse = accumulate(pulse, axis=1, factor=freq_factor, pad="edge")
    return to_dtype(pulse, "uint64")
