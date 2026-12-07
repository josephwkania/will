#!/usr/bin/env python3
"""
Test Pulse creation routines.
"""

# Can't use inits with pytest, this error is unavoidable
# pylint: disable=W0201

import numpy as np
import pytest

from will import calculate, create


def test_gaussian():
    """
    Test Gauss function
    """
    size = 10
    gauss = create.gaussian(np.linspace(0, 10, size), mu=10, sig=10)
    assert gauss.size == size
    np.testing.assert_allclose(gauss.max(), 1)


def test_skew_pulse():
    """
    Test the skewed pulse.
    """
    size = 5
    time_indices = np.arange(0, size)
    chan_indices = np.arange(0, size)
    chan_indices, time_indices = np.meshgrid(chan_indices, time_indices)
    gauss = create.skewed_gauss(
        x=chan_indices,
        y=time_indices,
        x_mu=size / 2,
        y_mu=size / 2,
        x_sig=1,
        y_sig=1,
        theta=np.pi / 5,
    )
    assert gauss.size == size**2


def test_pulse_with_tail():
    """
    Test making a pulse with exponential tail
    """
    num_samples = 10

    times = np.linspace(1, 256, num_samples)
    pulse = create.pulse_with_tail(times, 10)

    assert pulse.size == num_samples


def test_uniform_locations():
    """
    Test the uniform location generator.
    It should give integer locations withim a range.
    """
    start = -1
    stop = 10
    num_locations = 10
    uniform = create.uniform_locations(start, stop, num_locations)

    assert isinstance(uniform[0], np.integer)
    assert uniform.max() <= stop
    assert uniform.min() >= start
    assert uniform.size == num_locations


class TestGaussWithTailLocations:
    """
    Test gauss_with_tail_locations with both backends.
    """

    @staticmethod
    def test_rvs():
        """
        Test rvs backend
        """
        num_samples = 10
        locations = create.gauss_with_tail_locations(
            0.1, 1024, 20, num_samples, back_end="rvs"
        )
        assert isinstance(locations[0], np.integer)
        assert locations.size == num_samples

    @staticmethod
    def test_cdf():
        """
        Test rvs backend
        """
        num_samples = 10
        locations = create.gauss_with_tail_locations(
            0.1, 1024, 20, num_samples, back_end="cdf"
        )
        assert isinstance(locations[0], np.integer)
        assert locations.size == num_samples

    @staticmethod
    def test_not_implemented():
        """
        Test that not implemented is called
        """
        with pytest.raises(NotImplementedError):
            num_samples = 10
            create.gauss_with_tail_locations(0.1, 1024, 20, num_samples, back_end="joe")


class TestArbitraryArrayCdf:
    """
    Sampling locations from an array of weights.
    """

    @staticmethod
    def test_delta():
        """
        All the weight at one index: every draw lands there.
        """
        weights = np.array([0, 0, 0, 1, 0, 0, 0], dtype=float)
        drawn = create.arbitrary_array_cdf(weights, np.arange(7), 10000)
        np.testing.assert_array_equal(drawn, 3)

    @staticmethod
    def test_probabilities():
        """
        Each location is drawn in proportion to its weight, including the
        first, and zero weights are never drawn.
        """
        np.random.seed(2026)
        weights = np.array([0.2, 0.5, 0.0, 0.3])
        num = 400000
        drawn = create.arbitrary_array_cdf(weights, np.arange(4), num)
        counts = np.bincount(drawn.astype(int), minlength=4) / num
        np.testing.assert_allclose(counts, weights, atol=4 * np.sqrt(0.25 / num))
        assert counts[2] == 0

    @staticmethod
    def test_locations_and_input():
        """
        Returns the given locations, and leaves the caller's array unchanged
        when it shifts slightly negative weights.
        """
        weights = np.array([1.0, -1e-6, 3.0])
        before = weights.copy()
        drawn = create.arbitrary_array_cdf(weights, np.array([10, 20, 30]), 1000)
        assert set(np.unique(drawn)) <= {10.0, 20.0, 30.0}
        np.testing.assert_array_equal(weights, before)

    @staticmethod
    def test_gauss_pulse_sampling_unbiased():
        """
        A sampled GaussPulse has the centroid of its pdf in time and channel.
        """
        np.random.seed(7)
        pulse = create.GaussPulse(
            relative_intensities=1,
            sigma_times=0.00256,
            sigma_freqs=50,
            center_freqs=1400.0,
            pulse_thetas=0,
            offsets=0,
            dm=0,
            tau=0,
            chan_freqs=np.linspace(1919.0, 960.0, 64),
            tsamp=0.000256,
            spectral_index_alpha=0,
            nscint=0,
            phi=0,
        )
        num = 400000
        sampled = pulse.sample_pulse(num).astype(float)[: pulse.pulse_width]
        pdf = pulse.pulse_pdf

        def centroid(array, axis):
            profile = array.sum(axis=axis)
            return (profile * np.arange(len(profile))).sum() / profile.sum()

        # statistical error of the centroid is about sigma / sqrt(num) < 0.02
        np.testing.assert_allclose(centroid(sampled, 1), centroid(pdf, 1), atol=0.02)
        np.testing.assert_allclose(centroid(sampled, 0), centroid(pdf, 0), atol=0.02)


class TestBuildPulse:
    """
    Test that the location arrays correctly build the pulse
    """

    @staticmethod
    def test_total_power():
        """
        Should through an arrow is the total power of not correct
        Three dimensional array does not make sense here, so it
        should through an error
        """
        with pytest.raises(RuntimeError):
            create.build_pulse(10, 10, np.asarray([[2, 2], [2, 2], [1, 1]]))

    @staticmethod
    def test_location():
        """
        Test if locations are in the correct place
        """
        dynamic_spectra = create.build_pulse(10, 10, ((2, 2, 2), (2, 0, 2)))
        assert dynamic_spectra[2, 2] == 2
        assert dynamic_spectra[2, 0] == 1
        assert dynamic_spectra[3, 3] == 0


def test_spectral_index():
    """
    Test spectral_index, if alpha=0, should be ones
    """
    nchans = 10
    chans = np.linspace(960, 1400, nchans)
    ref = chans[len(chans) // 2]
    spec_array = create.spectral_index(chans, ref, 0)
    np.testing.assert_allclose(spec_array, np.ones(nchans))


def test_scintillation():
    """
    Test the scintillation. If nscint=0, nothing should happen
    """
    nchans = 10
    chans = np.linspace(960, 1400, nchans)
    ref = chans[len(chans) // 2]
    scint_array = create.scintillation(chans, ref, 0)
    np.testing.assert_allclose(scint_array, np.ones(nchans))


def _brute_exgauss(times, mu, sig, tau, smear):
    """The sample-averaged, smeared Gaussian (skewed_gauss_sample_average,
    tested on its own) delayed by u and summed over the exponential tail by
    the midpoint rule: an independent check of the closed form."""
    step = min(tau, 1.0) / 200
    delays = (np.arange(int(40 * tau / step)) + 0.5) * step
    weights = np.exp(-delays / tau)
    weights /= weights.sum()
    y = np.broadcast_to(times[None, :], (delays.size, times.size))
    shifted = create.skewed_gauss_sample_average(
        np.zeros_like(y), y, 0.0, mu + delays[:, None], 1e9, sig, 0.0, smear=smear
    )
    return weights @ shifted


@pytest.mark.parametrize(
    "sig, tau, smear",
    [
        (2.0, 0.3, 0.0),
        (2.0, 6.0, 0.0),
        (0.4, 0.7, 0.0),
        (1.5, 0.5, 3.0),
        (1.0, 4.0, 0.6),
    ],
)
def test_exgauss_sample_average(sig, tau, smear):
    """
    exgauss_sample_average matches a fine-grid convolution, keeps the total,
    and has centroid mu + tau and variance sig^2 + tau^2 + smear^2 / 12 + 1/12.
    """
    mu = 20.3
    times = np.arange(0.0, mu + 40 * tau + 20)  # long enough for the whole tail
    exact = create.exgauss_sample_average(times, mu, sig, tau, smear)
    brute = _brute_exgauss(times, mu, sig, tau, smear)
    np.testing.assert_allclose(exact, brute, rtol=0, atol=1e-5 * exact.max())
    np.testing.assert_allclose(exact.sum(), sig * np.sqrt(2 * np.pi), rtol=1e-9)
    mean = (exact * times).sum() / exact.sum()
    var = (exact * (times - mean) ** 2).sum() / exact.sum()
    # sample averages keep the centroid, and add 1/12 to the variance, of a
    # pulse smooth on the scale of a sample
    if sig >= 1:
        np.testing.assert_allclose(mean, mu + tau, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            var, sig**2 + tau**2 + smear**2 / 12 + 1 / 12, rtol=1e-6
        )


def test_exgauss_sample_average_no_tail():
    """
    With tau = 0 it is gaussian_sample_average (or, smeared, the smeared
    skewed_gauss_sample_average).
    """
    times = np.arange(0.0, 40.0)
    np.testing.assert_allclose(
        create.exgauss_sample_average(times, 12.3, 1.7, 0.0),
        create.gaussian_sample_average(times, 12.3, 1.7),
        rtol=0,
        atol=1e-14,
    )
    x, y = np.meshgrid(np.arange(4.0), times)
    np.testing.assert_allclose(
        create.exgauss_sample_average(y, 12.3, 1.7, 0.0, 2.5),
        create.skewed_gauss_sample_average(x, y, 1.5, 12.3, 1e9, 1.7, 0.0, smear=2.5)
        / np.exp(-((x - 1.5) ** 2) / (2 * 1e18)),
        rtol=0,
        atol=1e-12,
    )


def test_scatter_profile():
    """
    One unit-area exponential kernel per channel, with a scattering time that
    scales as frequency**-4.
    """
    nchans = 10
    tau = 4.0
    chans = np.linspace(960, 1400, nchans)
    ref = chans[len(chans) // 2]
    kernels = create.scatter_profile(chans, ref, tau)
    tau_nu = tau * (chans / ref) ** -4

    assert kernels.shape == (
        int(np.ceil(create.SCATTER_TAIL * tau_nu.max())) + 1,
        nchans,
    )
    np.testing.assert_allclose(kernels.sum(axis=0), 1)
    # after the first sample each kernel falls by exp(-1 / tau_nu) per sample
    np.testing.assert_allclose(-1 / np.log(kernels[2] / kernels[1]), tau_nu)
    np.testing.assert_allclose(-1 / np.log(kernels[6] / kernels[5]), tau_nu)
    # each sample holds the tail weighted by a triangle reaching the samples
    # either side; the tail starts at t = 0, so sample 0 has half a triangle
    step = 1 - np.exp(-1 / tau_nu)
    np.testing.assert_allclose(
        kernels[1] / kernels[0], tau_nu * step**2 / (1 - tau_nu * step), rtol=1e-10
    )


@pytest.mark.parametrize("tau", [0.05, 0.3, 2.0, 20.0, 200.0])
def test_scatter_profile_tail_mean(tau):
    """
    Each kernel's mean delay is its scattering time, to 1e-5 of it, also under
    a sample: the triangle weights put the tail's flux where linear
    interpolation would, and the default length keeps enough of the tail (a
    tail cut at 8 tau and renormalised is 0.27% early).
    """
    chans = np.linspace(1919.0, 960.0, 16)
    ref = chans[0]
    kernels = create.scatter_profile(chans, ref, tau)
    mean = (kernels * np.arange(len(kernels))[:, None]).sum(axis=0)
    tau_nu = tau * (chans / ref) ** -4
    assert np.all(np.abs(mean - tau_nu) <= 1e-5 * tau_nu)


@pytest.mark.parametrize("tau", [0.2, 0.7, 3.0])
def test_apply_scatter_profile_delay(tau):
    """
    Scattering a sampled pulse with apply_scatter_profile delays it by tau,
    also when tau is under a sample.
    """
    times = np.arange(200.0)
    profile = create.gaussian_sample_average(times, mu=60.3, sig=2.0)
    scattered = create.apply_scatter_profile(profile, np.array([1000.0]), 1000.0, tau)

    def centroid(p):
        return (p * times).sum() / p.sum()

    np.testing.assert_allclose(
        centroid(scattered) - centroid(profile), tau, rtol=0, atol=1e-6
    )


def test_scatter_profile_short_tau():
    """
    A scattering time much shorter than a sample leaves almost all the pulse in
    place and moves tau of it one sample later, delaying it by tau; tau=0
    gives a delta function.
    """
    chans = np.linspace(1400, 960, 8)
    short = create.scatter_profile(chans, chans[4], 1e-3)
    tau_nu = 1e-3 * (chans / chans[4]) ** -4
    assert short.shape == (2, chans.size)
    np.testing.assert_allclose(short[1], tau_nu, rtol=1e-12)
    np.testing.assert_allclose(short[0], 1 - tau_nu, rtol=1e-12)
    none = create.scatter_profile(chans, chans[4], 0)
    assert none.shape == (1, chans.size)
    np.testing.assert_allclose(none, 1)


@pytest.mark.parametrize("descending", [True, False])
def test_gauss_pulse_scattering_per_channel(descending):
    """
    GaussPulse delays each channel by its own scattering time,
    tau * (f / f_mid)**-4, and keeps each channel's energy.
    """
    nchans = 64
    tau = 6.0
    chan_freqs = np.linspace(1919.0, 960.0, nchans)
    if not descending:
        chan_freqs = chan_freqs[::-1].copy()
    common = {
        "relative_intensities": 1,
        "sigma_times": 0.000512,
        "sigma_freqs": 1e5,  # flat spectrum
        "center_freqs": 1400.0,
        "pulse_thetas": 0,
        "offsets": 0,
        "dm": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 0.000256,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    scattered = create.GaussPulse(tau=tau, **common).pulse_pdf
    plain = create.GaussPulse(tau=0, **common).pulse_pdf
    times = np.arange(scattered.shape[0])[:, None]

    def centroid(pdf):
        return (pdf * times[: len(pdf)]).sum(axis=0) / pdf.sum(axis=0)

    ref = chan_freqs[nchans // 2]
    tau_nu = tau * (chan_freqs / ref) ** -4
    delay = centroid(scattered) - centroid(plain)
    # exactly: the profile is built analytically and none of the tail is cut off
    assert np.all(np.abs(delay - tau_nu) <= 1e-4 * np.maximum(tau_nu, 1))
    energy_ratio = scattered.sum(axis=0) / plain.sum(axis=0)
    np.testing.assert_allclose(energy_ratio, energy_ratio.mean(), rtol=1e-3)


def test_simple_pulse_scattering():
    """
    SimpleGaussPulse gets one exponential tail with the given scattering time.
    """
    common = {
        "sigma_time": 0.000512,
        "sigma_freq": 100,
        "center_freq": 1400,
        "dm": 0,
        "chan_freqs": np.linspace(1919.0, 960.0, 64),
        "tsamp": 0.000256,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    tau = 10.0
    scattered = create.SimpleGaussPulse(tau=tau, **common).pulse_time_profile
    plain = create.SimpleGaussPulse(tau=0, **common).pulse_time_profile

    def centroid(profile):
        return (profile * np.arange(len(profile))).sum() / profile.sum()

    # exactly: the profile is built analytically and none of the tail is cut off
    np.testing.assert_allclose(
        centroid(scattered) - centroid(plain), tau, rtol=0, atol=1e-4 * tau
    )


def test_scattering_times_index():
    """
    tau * (f / ref)**index, with index -4 unless given.
    """
    chans = np.linspace(1919.0, 960.0, 16)
    np.testing.assert_allclose(
        create.scattering_times(chans, 1000.0, 3.0), 3.0 * (chans / 1000.0) ** -4
    )
    np.testing.assert_allclose(
        create.scattering_times(chans, 1000.0, 3.0, -4.4),
        3.0 * (chans / 1000.0) ** -4.4,
    )
    with pytest.raises(ValueError):
        create.scattering_times(chans, 0.0, 3.0)


def _scattering_pulse_args(chan_freqs):
    """A flat-spectrum, unscattered-in-frequency pulse for GaussPulse."""
    return {
        "relative_intensities": 1,
        "sigma_times": 0.000512,
        "sigma_freqs": 1e5,  # flat spectrum
        "center_freqs": 1400.0,
        "pulse_thetas": 0,
        "offsets": 0,
        "dm": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 0.000256,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }


def _simple_scattering_pulse_args(chan_freqs):
    """The same for SimpleGaussPulse."""
    return {
        "sigma_time": 0.000512,
        "sigma_freq": 100,
        "center_freq": 1400,
        "dm": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 0.000256,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }


def test_scattering_reference_default():
    """
    Without tau_ref_freq and scatter_index, pulses are exactly those with the
    middle channel and -4 given explicitly.
    """
    chan_freqs = np.linspace(1919.0, 960.0, 64)
    explicit = {"tau_ref_freq": chan_freqs[32], "scatter_index": -4.0}
    common = _scattering_pulse_args(chan_freqs)
    np.testing.assert_array_equal(
        create.GaussPulse(tau=6.0, **common).pulse_pdf,
        create.GaussPulse(tau=6.0, **common, **explicit).pulse_pdf,
    )
    common = _simple_scattering_pulse_args(chan_freqs)
    np.testing.assert_array_equal(
        create.SimpleGaussPulse(tau=6.0, **common).pulse_pdf,
        create.SimpleGaussPulse(tau=6.0, **common, **explicit).pulse_pdf,
    )


@pytest.mark.parametrize("index", [-4.0, -4.4])
@pytest.mark.parametrize("descending", [True, False])
def test_gauss_pulse_tau_ref_freq(descending, index):
    """
    With tau_ref_freq, each channel is delayed by the full tail's mean for
    tau * (f / tau_ref_freq)**scatter_index.
    """
    tau = 3.0
    ref = 1000.0
    chan_freqs = np.linspace(1919.0, 960.0, 64)
    if not descending:
        chan_freqs = chan_freqs[::-1].copy()
    common = _scattering_pulse_args(chan_freqs)
    scattered = create.GaussPulse(
        tau=tau, tau_ref_freq=ref, scatter_index=index, **common
    ).pulse_pdf
    plain = create.GaussPulse(tau=0, **common).pulse_pdf
    times = np.arange(scattered.shape[0])[:, None]

    def centroid(pdf):
        return (pdf * times[: len(pdf)]).sum(axis=0) / pdf.sum(axis=0)

    tau_nu = tau * (chan_freqs / ref) ** index
    delay = centroid(scattered) - centroid(plain)
    assert np.all(np.abs(delay - tau_nu) <= 1e-4 * np.maximum(tau_nu, 1))


def test_gauss_pulse_tau_ref_freq_channel_order():
    """
    With tau_ref_freq, a pulse does not depend on the channel order. Without
    it, tau is the scattering time of the middle channel, chan_freqs[32],
    which is a different frequency for ascending and descending channels.
    """
    chan_freqs = np.linspace(1919.0, 960.0, 64)

    def pulse(freqs, **kwargs):
        return create.GaussPulse(
            tau=6.0, **_scattering_pulse_args(freqs), **kwargs
        ).pulse_pdf

    descending = pulse(chan_freqs, tau_ref_freq=1000.0)
    ascending = pulse(chan_freqs[::-1].copy(), tau_ref_freq=1000.0)
    np.testing.assert_allclose(ascending[:, ::-1], descending, rtol=0, atol=1e-12)

    # without it the most scattered channel's tail, so even the window, differs
    descending = pulse(chan_freqs)
    ascending = pulse(chan_freqs[::-1].copy())
    assert ascending.shape != descending.shape


@pytest.mark.parametrize("index", [-4.0, -4.4])
def test_simple_pulse_tau_ref_freq(index):
    """
    SimpleGaussPulse's one tail is the middle channel's,
    tau * (chan_freqs[32] / tau_ref_freq)**scatter_index.
    """
    chan_freqs = np.linspace(1919.0, 960.0, 64)
    common = _simple_scattering_pulse_args(chan_freqs)
    tau = 30.0
    ref = 1000.0
    scattered = create.SimpleGaussPulse(
        tau=tau, tau_ref_freq=ref, scatter_index=index, **common
    ).pulse_time_profile
    plain = create.SimpleGaussPulse(tau=0, **common).pulse_time_profile

    def centroid(profile):
        return (profile * np.arange(len(profile))).sum() / profile.sum()

    mid = chan_freqs[32]
    tau_mid = tau * (mid / ref) ** index
    np.testing.assert_allclose(
        centroid(scattered) - centroid(plain[: len(scattered)]),
        tau_mid,
        rtol=0,
        atol=1e-4 * tau_mid,
    )


@pytest.mark.parametrize("tau_ref_freq", [0.0, -1000.0])
def test_tau_ref_freq_positive(tau_ref_freq):
    """
    A reference frequency that is not positive is refused.
    """
    chan_freqs = np.linspace(1919.0, 960.0, 64)
    with pytest.raises(ValueError):
        create.GaussPulse(
            tau=6.0, tau_ref_freq=tau_ref_freq, **_scattering_pulse_args(chan_freqs)
        )
    with pytest.raises(ValueError):
        create.SimpleGaussPulse(
            tau=6.0,
            tau_ref_freq=tau_ref_freq,
            **_simple_scattering_pulse_args(chan_freqs),
        )


@pytest.mark.parametrize("index", [-4.0, -4.4])
def test_gauss_pulse_sub_sample_scattering_delay(index):
    """
    Scattering by an exponential tail delays a pulse's centroid by exactly tau,
    whatever tau is. A pulse a few samples wide is smooth on the scale of a
    sample, so the centroid of its sample averages is its true centroid, and
    each channel's measured delay should be its tau_nu, to well under 1e-3
    sample, also where tau_nu is under a sample.

    L-band, 32 us samples, sigma 50 us (1.6 samples), tau 0.3 ms at 1 GHz:
    tau_nu runs from 0.69 samples (index -4) or 0.53 (-4.4) at the top of the
    band to 11 at the bottom. The scattering kernel puts the first half sample
    of the tail at t = 0 and each later sample's flux at its centre, so the
    delay comes out 1 / (2 sinh(1 / 2 tau_nu)): 8% short at the top of the band
    with index -4, 13% with -4.4.
    """
    tsamp = 32e-6
    chan_freqs = np.linspace(1918.1, 961.9, 256)
    common = {
        "relative_intensities": 1,
        "sigma_times": 50e-6,
        "sigma_freqs": 1e5,  # flat spectrum
        "center_freqs": 1400.0,
        "pulse_thetas": 0,
        "offsets": 0,
        "dm": 0,
        "chan_freqs": chan_freqs,
        "tsamp": tsamp,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    tau = 0.3e-3 / tsamp
    scattered = create.GaussPulse(
        tau=tau, tau_ref_freq=1000.0, scatter_index=index, **common
    ).pulse_pdf
    plain = create.GaussPulse(tau=0, **common).pulse_pdf
    times = np.arange(scattered.shape[0])[:, None]

    def centroid(pdf):
        return (pdf * times[: len(pdf)]).sum(axis=0) / pdf.sum(axis=0)

    tau_nu = tau * (chan_freqs / 1000.0) ** index
    delay = centroid(scattered) - centroid(plain)
    error = delay / tau_nu - 1
    worst = np.abs(error).argmax()
    assert np.all(np.abs(delay - tau_nu) <= 1e-3 * np.maximum(tau_nu, 1)), (
        f"delay {delay[worst]:.4f} samples for tau_nu {tau_nu[worst]:.4f} at "
        f"{chan_freqs[worst]:.0f} MHz: {error[worst]:+.1%}"
    )


class TestOptimalBoxcarWidth:
    """
    Test the optimal boxcar width against square and
    Gaussian pulse.
    """

    @staticmethod
    def test_square():
        """
        Test if the best boxcar width is returned for square
        pulse
        """
        time_profile = np.zeros(70)
        time_profile[20:40] += 1
        widths = np.arange(2, 60)
        opt = create.optimal_boxcar_width(time_profile, widths)
        assert opt == 20

    @staticmethod
    def test_gauss():
        """
        Test if the best boxcarwidth is returned for a
        Gauss pulse
        """
        time_profile = np.linspace(0, 100, 100)
        time_profile = create.gaussian(time_profile, mu=50, sig=10)
        widths = np.arange(2, 60)
        opt = create.optimal_boxcar_width(time_profile, widths)
        assert 15 < opt < 30


class TestSimplePulse:
    """
    Test the simple pulse
    """

    def setup_class(self):
        """
        Create the pulse
        """
        nchans = 4096
        bandpass = np.ones(nchans)
        self.splice = slice(2000, 2048)
        bandpass[self.splice] = 0
        self.simple_pulse = create.SimpleGaussPulse(
            0.01,
            dm=10,
            tau=5,
            chan_freqs=np.linspace(1919, 960, nchans),
            sigma_freq=600,
            center_freq=1500,
            tsamp=0.000256,
            spectral_index_alpha=1,
            nscint=1,
            phi=1,
            bandpass=bandpass,
        )
        self.num_samples = 10000
        self.pulse = self.simple_pulse.sample_pulse(self.num_samples)

    def test_power(self):
        """
        Test the powser levels
        """
        assert self.pulse.sum() == self.num_samples

    def test_bandpass(self):
        """
        Zero weights at the slice, these should be zero
        """
        assert self.pulse[:, self.splice].sum() < 10

    def test_optimal_width(self):
        """
        Test optimal location
        """
        optimal_width = self.simple_pulse.optimal_boxcar_width
        assert optimal_width > 0
        assert optimal_width < self.pulse.shape[0]

    def test_center(self):
        """
        Test optimal location
        """
        center = self.simple_pulse.pulse_center
        assert center > 0
        assert center < self.pulse.shape[0]


class TestTwoDimensionalPulse:
    """
    Test the two dimensional pdf.
    """

    def setup_class(self):
        """
        Create the pdf and pulse object
        """
        size_pdf = 100
        self.num_samples = 10000
        pulse_pdf = np.zeros((size_pdf, size_pdf))
        self.sin = np.sin(np.linspace(0, np.pi, size_pdf))
        self.sin /= self.sin.sum()
        pulse_pdf += self.sin[:, None]
        self.twod_pulse = create.TwoDimensionalPulse(
            pulse_pdf=pulse_pdf,
            chan_freqs=np.linspace(1919, 960, size_pdf),
            tsamp=0.000256,
            dm=155,
        )
        self.pulse = self.twod_pulse.sample_pulse(nsamp=self.num_samples)

    def test_bandpass(self):
        """
        Pulse pdf should be what we put it in.
        """
        assert np.allclose(self.twod_pulse.pulse_pdf.mean(axis=1), self.sin)

    def test_optimal_width(self):
        """
        Test optimal location
        """
        optimal_width = self.twod_pulse.optimal_boxcar_width
        assert optimal_width > 0
        assert optimal_width < self.pulse.shape[0]

    def test_center(self):
        """
        Test optimal location
        """
        center = self.twod_pulse.pulse_center
        assert center > 0
        assert center < self.pulse.shape[0]


class TestGaussPulse:
    """
    Test the multicomponent pulse
    """

    def setup_class(self):
        """
        Create the pulse
        """
        self.nchans = 4096
        self.bandpass = np.ones(self.nchans)
        self.splice = slice(2000, 2048)
        self.bandpass[self.splice] = 0

        self.num_samples = 10000
        self.complex_pulse = create.GaussPulse(
            relative_intensities=(1, 0.8, 0.8, 0.8),
            sigma_times=(0.005, 0.001, 0.001, 0.006),
            sigma_freqs=(150, 120, 120, 90),
            pulse_thetas=(0, 0, 0, -np.pi / 60),
            center_freqs=(1500, 1400, 1350, 1200),
            dm=155,
            tau=25,
            offsets=(0, 0.01536, 0.02304, 0.03968),  # all from start of window
            chan_freqs=np.linspace(1919, 960, self.nchans),
            tsamp=0.000256,
            spectral_index_alpha=0,
            nscint=2,
            phi=0,
            bandpass=self.bandpass,
            dm_interchan_smear=False,
        )
        # pulse with 3e5 samples
        self.pulse = self.complex_pulse.sample_pulse(nsamp=self.num_samples)

    def test_power(self):
        """
        Test the powser levels
        """
        assert self.pulse.sum() == self.num_samples

    def test_bandpass(self):
        """
        Zero weights at the slice, these should be zero
        but might be small.
        """
        assert self.pulse[:, self.splice].sum() < 10

    def test_optimal_width(self):
        """
        Test optimal location
        """
        optimal_width = self.complex_pulse.optimal_boxcar_width
        assert optimal_width > 0
        assert optimal_width < self.pulse.shape[0]

    def test_center(self):
        """
        Test optimal location
        """
        center = self.complex_pulse.pulse_center
        assert center > 0
        assert center < self.pulse.shape[0]

    def test_missing_value(self):
        """
        If values are not provided for all pulses,
        raise ValueError.
        """
        with pytest.raises(ValueError):
            create.GaussPulse(
                relative_intensities=(1, 0.8, 0.8),  # only 3
                sigma_times=(0.005, 0.001, 0.001, 0.006),
                sigma_freqs=(150, 120, 120, 90),
                pulse_thetas=(0, 0, 0, -np.pi / 60),
                center_freqs=(1500, 1400, 1350, 1200),
                dm=155,
                tau=25,
                offsets=(0, 0.01536, 0.02304, 0.03968),
                chan_freqs=np.linspace(1919, 960, self.nchans),
                tsamp=0.000256,
                spectral_index_alpha=1.1,
                nscint=2,
                phi=0,
                dm_interchan_smear=True,
            )

    def test_dm_smear(self):
        """
        Check if pulse is made when interchannel DM smearing is
        on.
        """
        nsamp = 1000
        complex_pulse = create.GaussPulse(
            relative_intensities=1,
            sigma_times=0.005,
            sigma_freqs=150,
            pulse_thetas=0,
            center_freqs=1500,
            dm=2000,
            tau=25,
            offsets=0,
            chan_freqs=np.linspace(1919, 960, self.nchans),
            tsamp=0.000256,
            spectral_index_alpha=1.1,
            nscint=2,
            phi=0,
            bandpass=self.bandpass,
            dm_interchan_smear=True,
        )
        assert nsamp == complex_pulse.sample_pulse(nsamp=nsamp).sum()


def test_filter_weights():
    """
    Test the filter_weights by creating a dynamic
    spectra with a bandstop filter
    """
    nchans = 512
    nsamps = 16
    dynamic = 150 * np.ones(nchans)
    diff = 150
    start = 200
    dynamic[start : start + diff] = 0
    dynamic = dynamic + np.random.normal(size=nchans * nsamps).reshape(nsamps, nchans)
    weights = create.filter_weights(dynamic, smooth_sigma=5)

    np.testing.assert_allclose(weights[start + diff // 2], 0)
    np.testing.assert_allclose(weights[start // 2], 1)

    assert len(create.filter_weights(dynamic, smooth_sigma=0))


class TestDynamicCreator:
    """
    Test dynamic spectra creators
    """

    def setup_class(self):
        """
        Create dynamic spectra
        """
        self.nchans = 128
        self.nsamps = 2**8
        self.medians = 15 * np.ones(self.nchans)
        self.medians[10:15] += 10
        self.stds = 5 * np.ones(self.nchans)
        self.stds[60:70] += 14
        self.dynamic = create.dynamic_from_statistics(
            self.medians, self.stds, dtype=np.uint8, nsamps=self.nsamps
        )

    def test_dynamic_from_statistics(self):
        """
        Test dynamic_from_statistics returns resonoable results
        """
        assert (self.nsamps, self.nchans) == (self.dynamic.shape)
        np.testing.assert_array_almost_equal(
            self.medians, np.median(self.dynamic, axis=0), decimal=-1
        )
        np.testing.assert_array_almost_equal(
            self.stds, self.dynamic.std(axis=0), decimal=-1
        )

    def test_clone_spectra(self):
        """
        Test cloning the above dynamic spectra
        """
        dynamic_clone = create.clone_spectra(self.dynamic)
        np.testing.assert_array_almost_equal(
            self.medians, np.median(dynamic_clone, axis=0), decimal=-1
        )
        np.testing.assert_array_almost_equal(
            self.stds, dynamic_clone.std(axis=0), decimal=-1
        )

        clone_shape = create.clone_spectra(self.dynamic, median_filter_length=2).shape
        assert clone_shape == self.dynamic.shape


@pytest.mark.parametrize("descending", [True, False])
def test_center_freq_channel_order(descending):
    """
    center_freq lands at the requested frequency in both channel orders.
    """
    chan_freqs = np.linspace(960.0, 1919.0, 4096)
    if descending:
        chan_freqs = chan_freqs[::-1].copy()
    channel_bw = np.abs(chan_freqs[1] - chan_freqs[0])
    center_freq = 1400.0
    common = {
        "dm": 0,
        "tau": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 0.000256,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    simple = create.SimpleGaussPulse(
        sigma_time=0.001, sigma_freq=100, center_freq=center_freq, **common
    )
    multi = create.GaussPulse(
        relative_intensities=[1],
        sigma_times=[0.001],
        sigma_freqs=[100],
        center_freqs=[center_freq],
        pulse_thetas=[0],
        offsets=[0],
        **common,
    )
    simple_peak = chan_freqs[simple.pulse_freq_profile.argmax()]
    multi_peak = chan_freqs[multi.pulse_pdf.sum(axis=0).argmax()]
    assert np.abs(simple_peak - center_freq) <= channel_bw
    assert np.abs(multi_peak - center_freq) <= channel_bw


def _fine_average(function, positions, oversample=4000):
    """
    Average a function over unit samples centred on positions, numerically
    (midpoint rule).
    """
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    return np.mean([function(positions + offset) for offset in offsets], axis=0)


@pytest.mark.parametrize("sig", [0.2, 0.7, 1.6, 5.0])
@pytest.mark.parametrize("mu", [10.0, 10.3, 10.5])
def test_gaussian_sample_average(sig, mu):
    """
    Exact sample average of the Gaussian: matches a numerical average and
    keeps the area, sig * sqrt(2 pi), for any width. For widths of a sample or
    more the sampled pulse also keeps the centroid, mu, and for wide pulses
    equals point values.
    """
    domain = np.arange(-40, 61, dtype=float)
    averaged = create.gaussian_sample_average(domain, mu, sig)
    expected = _fine_average(lambda t: create.gaussian(t, mu, sig), domain)
    np.testing.assert_allclose(averaged, expected, atol=2e-6)
    np.testing.assert_allclose(averaged.sum(), sig * np.sqrt(2 * np.pi), rtol=1e-6)
    if sig >= 1:
        # off by about exp(-2 pi^2 sig^2), which is 3e-9 at sig = 1
        np.testing.assert_allclose(
            (averaged * domain).sum() / averaged.sum(), mu, atol=1e-6
        )
    if sig >= 5:
        np.testing.assert_allclose(
            averaged, create.gaussian(domain, mu, sig), atol=1 / (20 * sig**2)
        )


@pytest.mark.parametrize("theta", [0, np.pi / 7, -np.pi / 60])
@pytest.mark.parametrize("y_sig", [0.3, 1.2, 4.0])
def test_skewed_gauss_sample_average(theta, y_sig):
    """
    Exact sample average in time of the tilted 2D Gaussian matches a
    numerical average, for any angle.
    """
    chans, times = np.meshgrid(np.arange(0, 40.0), np.arange(0, 30.0))
    kwargs = {"x_mu": 18.4, "y_mu": 12.3, "x_sig": 6.0, "y_sig": y_sig, "theta": theta}
    averaged = create.skewed_gauss_sample_average(chans, times, **kwargs)
    expected = _fine_average(
        lambda t: create.skewed_gauss(chans, t, **kwargs), times.astype(float)
    )
    np.testing.assert_allclose(averaged, expected, atol=2e-6)


@pytest.mark.parametrize("theta", [0, np.pi / 7])
@pytest.mark.parametrize("y_sig", [0.3, 2.0])
@pytest.mark.parametrize("smear", [0.2, 0.9, 7.5])
def test_skewed_gauss_sample_average_smear(theta, y_sig, smear):
    """
    Smearing equals averaging the unsmeared profile over centres spread
    across the boxcar (numerically), keeps the total and the centroid, and
    adds smear**2 / 12 to the variance, also for boxcars under a sample.
    """
    chans, times = np.meshgrid(np.arange(0, 40.0), np.arange(-20.0, 60.0))
    kwargs = {"x_mu": 18.4, "x_sig": 6.0, "y_sig": y_sig, "theta": theta}
    smeared = create.skewed_gauss_sample_average(
        chans, times, y_mu=20.3, smear=smear, **kwargs
    )
    shifts = (np.arange(2000) + 0.5) / 2000 * smear - smear / 2
    expected = np.mean(
        [
            create.skewed_gauss_sample_average(chans, times, y_mu=20.3 + u, **kwargs)
            for u in shifts
        ],
        axis=0,
    )
    np.testing.assert_allclose(smeared, expected, atol=1e-6)
    plain = create.skewed_gauss_sample_average(chans, times, y_mu=20.3, **kwargs)
    np.testing.assert_allclose(smeared.sum(axis=0), plain.sum(axis=0), rtol=1e-10)

    def moments(profile):
        mean = (profile * times).sum(axis=0) / profile.sum(axis=0)
        var = (profile * (times - mean) ** 2).sum(axis=0) / profile.sum(axis=0)
        return mean, var

    if y_sig >= 1:
        # the moments of sampled profiles equal those of the continuous ones
        # only for profiles wider than a sample; narrower ones alias
        mean_smeared, var_smeared = moments(smeared)
        mean_plain, var_plain = moments(plain)
        np.testing.assert_allclose(mean_smeared, mean_plain, atol=1e-9)
        np.testing.assert_allclose(var_smeared - var_plain, smear**2 / 12, rtol=1e-7)


def test_skewed_gauss_sample_average_smear_per_channel():
    """
    One smearing width per channel; zero leaves a channel unchanged, and
    tiny widths approach it continuously. Negative widths are refused.
    """
    chans, times = np.meshgrid(np.arange(4.0), np.arange(30.0))
    kwargs = {"x_mu": 1.5, "y_mu": 12.0, "x_sig": 3.0, "y_sig": 1.0, "theta": 0}
    widths = np.array([0.0, 1e-6, 0.5, 4.0])
    smeared = create.skewed_gauss_sample_average(
        chans, times, smear=widths[None, :], **kwargs
    )
    plain = create.skewed_gauss_sample_average(chans, times, **kwargs)
    np.testing.assert_array_equal(smeared[:, 0], plain[:, 0])
    np.testing.assert_allclose(smeared[:, 1], plain[:, 1], atol=1e-12)
    for j in (2, 3):
        single = create.skewed_gauss_sample_average(
            chans, times, smear=widths[j], **kwargs
        )
        np.testing.assert_array_equal(smeared[:, j], single[:, j])
    with pytest.raises(ValueError):
        create.skewed_gauss_sample_average(chans, times, smear=-1.0, **kwargs)


@pytest.mark.parametrize("dm", [1.0, 30.0])
def test_gauss_pulse_dm_smear(dm):
    """
    dm_interchan_smear smears each channel by the dispersion delay across
    it, unrounded: the spectrum and the arrival times are unchanged and each
    channel's variance grows by smear**2 / 12. Before, the smearing was 10x
    too small, rounded to whole samples (so it vanished at DM 1), and the
    boxcars were scaled by 1 / sqrt(width), which tilted the spectrum.
    """
    tsamp = 1e-3
    chan_freqs = np.linspace(400.0, 300.0, 64)
    common = {
        "relative_intensities": 1,
        "sigma_times": 2 * tsamp,
        "sigma_freqs": 1000.0,
        "center_freqs": 350.0,
        "pulse_thetas": 0,
        "offsets": 0,
        "dm": dm,
        "tau": 0,
        "chan_freqs": chan_freqs,
        "tsamp": tsamp,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    plain = create.GaussPulse(**common).expected_pulse(1e6)
    smeared_pulse = create.GaussPulse(**common, dm_interchan_smear=True)
    smeared = smeared_pulse.expected_pulse(1e6)
    width = np.abs(chan_freqs[1] - chan_freqs[0])
    edges = np.concatenate([chan_freqs - width / 2, chan_freqs + width / 2])
    edge_delays = calculate.dispersion_delays_samples(dm, edges, tsamp)
    smear = edge_delays[:64] - edge_delays[64:]
    np.testing.assert_allclose(smeared_pulse.dm_smear_samples, smear, rtol=1e-12)

    # equal up to the tails cut at the window edges (6e-5 of the pulse)
    np.testing.assert_allclose(smeared.sum(axis=0), plain.sum(axis=0), rtol=2e-5)
    times = np.arange(smeared.shape[0])[:, None]
    plain_times = np.arange(plain.shape[0])[:, None]
    # the smeared window starts later by the extra lead it needs; the tails
    # cut at the window edges move centroids by up to 1e-4 samples
    lead = np.ceil(smear.max() / 2)
    np.testing.assert_allclose(
        _channel_centroids(smeared) - lead, _channel_centroids(plain), atol=3e-4
    )

    def variance(profile, times):
        mean = _channel_centroids(profile)
        return (profile * (times - mean) ** 2).sum(axis=0) / profile.sum(axis=0)

    # the tails cut at 4 sigma change the variances by up to 1e-3 samples**2;
    # at DM 1 the smearing adds 0.003 to 0.006 (and nothing before)
    np.testing.assert_allclose(
        variance(smeared, times) - variance(plain, plain_times),
        smear**2 / 12,
        rtol=1e-3,
        atol=1e-3,
    )


def test_simple_pulse_sub_sample_width():
    """
    SimpleGaussPulse keeps widths that are not whole samples. Before, sig was
    rounded: 0.3 samples gave an empty pulse and 0.7 or 1.6 became 1 or 2.
    Now the pulse holds the right area, and from a sample up its centroid is
    4 sig and its variance sig**2 plus the 1/12 sample**2 of averaging over a
    sample.
    """
    tsamp = 0.000256
    for sig in (0.3, 0.7, 1.6, 2.5):
        pulse = create.SimpleGaussPulse(
            sigma_time=sig * tsamp,
            sigma_freq=0.1,  # narrower than a channel
            center_freq=1400.1,
            dm=0,
            tau=0,
            chan_freqs=np.linspace(1919.0, 960.0, 4096),
            tsamp=tsamp,
            spectral_index_alpha=0,
            nscint=0,
            phi=0,
        )
        profile = pulse.pulse_time_profile
        # the pulse window ends 4 sig either side, which loses 6e-5 of the area
        np.testing.assert_allclose(profile.sum(), sig * np.sqrt(2 * np.pi), rtol=1e-4)
        if sig >= 1:
            times = np.arange(len(profile))
            mean = (profile * times).sum() / profile.sum()
            variance = (profile * (times - mean) ** 2).sum() / profile.sum()
            # to within the 4-sigma cut of the pulse window (variance: about 0.1%)
            np.testing.assert_allclose(mean, 4 * sig, atol=1e-4)
            np.testing.assert_allclose(variance, sig**2 + 1 / 12, rtol=3e-3)
        assert pulse.pulse_freq_profile.sum() > 0
        assert pulse.sample_pulse(1000).sum() == 1000


def test_gauss_pulse_sub_sample_offset():
    """
    GaussPulse places components to a fraction of a sample (before, offsets
    were rounded to whole samples, so 0.3 samples did not move the pulse).
    """
    tsamp = 0.000256
    common = {
        "relative_intensities": 1,
        "sigma_times": 1.0 * tsamp,
        "sigma_freqs": 200,
        "center_freqs": 1400.0,
        "pulse_thetas": 0,
        "dm": 0,
        "tau": 0,
        "chan_freqs": np.linspace(1919.0, 960.0, 256),
        "tsamp": tsamp,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }

    def centroid(pdf):
        profile = pdf.sum(axis=1)
        return (profile * np.arange(len(profile))).sum() / profile.sum()

    base = create.GaussPulse(offsets=0, **common).pulse_pdf
    shifted = create.GaussPulse(offsets=0.3 * tsamp, **common).pulse_pdf
    # to within the 4-sigma cut of the pulse window
    np.testing.assert_allclose(centroid(shifted) - centroid(base), 0.3, atol=1e-4)


def test_non_positive_width():
    """
    Zero widths are rejected rather than giving an empty pulse.
    """
    with pytest.raises(ValueError):
        create.GaussPulse(
            relative_intensities=1,
            sigma_times=0,
            sigma_freqs=200,
            center_freqs=1400.0,
            pulse_thetas=0,
            offsets=0,
            dm=0,
            tau=0,
            chan_freqs=np.linspace(1919.0, 960.0, 64),
            tsamp=0.000256,
            spectral_index_alpha=0,
            nscint=0,
            phi=0,
        )


def _dispersion_common(descending, nchans=64):
    """
    Shared arguments for the dispersion tests: a flat-spectrum pulse at
    DM 300 on a GREENBURST-like band.
    """
    chan_freqs = np.linspace(1919.0, 960.0, nchans)
    if not descending:
        chan_freqs = chan_freqs[::-1].copy()
    return chan_freqs, {
        "dm": 300.0,
        "tau": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 256e-6,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }


def _channel_centroids(pulse):
    times = np.arange(pulse.shape[0])[:, None]
    return (pulse * times).sum(axis=0) / pulse.sum(axis=0)


def _exact_delays(chan_freqs):
    return 4148.808 * 300.0 * (chan_freqs**-2 - chan_freqs.max() ** -2) / 256e-6


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("theta", [0.0, 0.01])
def test_gauss_pulse_exact_dispersion(descending, theta):
    """
    GaussPulse puts each channel at its exact delay after the highest
    frequency, to a fraction of a sample, in either channel order and for a
    tilted component: the pdf with its fractional delays, shifted by whole
    samples, arrives where the undispersed pulse does plus the exact delay.
    """
    chan_freqs, common = _dispersion_common(descending)
    shape = {
        "relative_intensities": 1,
        "sigma_times": 2 * 256e-6,
        "sigma_freqs": 1e4,
        "center_freqs": 1440.0,
        "pulse_thetas": theta,
        "offsets": 0,
    }
    pulse = create.GaussPulse(**shape, **common)
    plain = create.GaussPulse(**shape, **dict(common, dm=0.0))
    dispersed = calculate.shift_channels(pulse.pulse_pdf, pulse.dispersion_shifts)
    delay = _channel_centroids(dispersed) - _channel_centroids(plain.pulse_pdf)
    np.testing.assert_allclose(delay, _exact_delays(chan_freqs), atol=1e-3)


@pytest.mark.parametrize("descending", [True, False])
def test_sampled_pulse_exact_dispersion(descending):
    """
    Sampled pulses arrive at the exact delays too, within photon noise (before,
    each channel was off by its delay's rounding error, up to half a sample,
    and ascending channels were dispersed the wrong way).
    """
    chan_freqs, common = _dispersion_common(descending)
    exact = _exact_delays(chan_freqs)
    top = np.argmax(chan_freqs)
    np.random.seed(11)
    for pulse in (
        create.GaussPulse(
            relative_intensities=1,
            sigma_times=3 * 256e-6,
            sigma_freqs=1e4,
            center_freqs=1440.0,
            pulse_thetas=0,
            offsets=0,
            **common,
        ),
        create.SimpleGaussPulse(
            sigma_time=3 * 256e-6, sigma_freq=1e4, center_freq=1440.0, **common
        ),
    ):
        sampled = pulse.sample_pulse(2_000_000).astype(float)
        arrival = _channel_centroids(sampled)
        residual = (arrival - arrival[top]) - exact
        # photon noise on each channel's centroid: about 3 / sqrt(31000) = 0.02
        assert np.abs(residual).max() < 0.1
        rounding = np.round(exact) - exact
        assert abs(np.corrcoef(residual, rounding)[0, 1]) < 0.5


@pytest.mark.parametrize("descending", [True, False])
def test_two_dimensional_pulse_whole_sample_dispersion(descending):
    """
    TwoDimensionalPulse delays each channel by its delay rounded to a whole
    sample, later at lower frequencies in either channel order.
    """
    chan_freqs, common = _dispersion_common(descending, nchans=32)
    pdf = np.zeros((10, 32))
    pdf[3] = 1.0
    pulse = create.TwoDimensionalPulse(
        pulse_pdf=pdf, chan_freqs=chan_freqs, tsamp=256e-6, dm=300.0
    )
    np.random.seed(5)
    sampled = pulse.sample_pulse(50000)
    first = np.array([np.flatnonzero(sampled[:, i])[0] for i in range(32)])
    np.testing.assert_array_equal(first - 3, np.round(_exact_delays(chan_freqs)))


@pytest.mark.parametrize("theta", [0.0, 0.02, -0.02, 0.1, -0.1, 0.3])
def test_gauss_pulse_tilted_window(theta):
    """
    The window holds a tilted component whole (before, it held 89% at
    theta = 0.1 for a 300 MHz-wide spectrum), and untilted pulses keep the
    window length they had.
    """
    chan_freqs = np.linspace(1919.0, 960.0, 256)
    channel_bw = 959.0 / 255
    common = {
        "relative_intensities": 1,
        "sigma_times": 2 * 256e-6,
        "sigma_freqs": 300.0,
        "center_freqs": 1440.0,
        "pulse_thetas": theta,
        "offsets": 0,
        "dm": 0,
        "tau": 0,
        "chan_freqs": chan_freqs,
        "tsamp": 256e-6,
        "spectral_index_alpha": 0,
        "nscint": 0,
        "phi": 0,
    }
    pulse = create.GaussPulse(**common)
    chans, times = np.meshgrid(np.arange(256.0), np.arange(-3000.0, 3000.0))
    whole = create.skewed_gauss_sample_average(
        chans,
        times,
        x_mu=(1440.0 - 960.0) / channel_bw,
        y_mu=0.0,
        x_sig=300.0 / channel_bw,
        y_sig=2.0,
        theta=theta,
    ).sum()
    np.testing.assert_allclose(pulse.pulse_pdf.sum(), whole, rtol=1e-4)
    if theta == 0:
        assert pulse.pulse_width == 33  # 16 sigma + 1, as before


@pytest.mark.parametrize("kind", ["simple", "gauss", "two_dimensional"])
def test_expected_pulse(kind):
    """
    expected_pulse has the shape of a sampled pulse, sums to the energy, is
    the mean of sampled pulses, and (for the analytic classes) arrives at
    the exact dispersion delays.
    """
    chan_freqs, common = _dispersion_common(True, nchans=32)
    if kind == "simple":
        pulse = create.SimpleGaussPulse(
            sigma_time=2 * 256e-6, sigma_freq=300.0, center_freq=1440.0, **common
        )
    elif kind == "gauss":
        pulse = create.GaussPulse(
            relative_intensities=1,
            sigma_times=2 * 256e-6,
            sigma_freqs=300.0,
            center_freqs=1440.0,
            pulse_thetas=0,
            offsets=0,
            **common,
        )
    else:
        pdf = np.zeros((12, 32))
        pdf[4:8] = 1.0
        pulse = create.TwoDimensionalPulse(
            pulse_pdf=pdf, chan_freqs=chan_freqs, tsamp=256e-6, dm=300.0
        )
    energy = 2.5e6
    expected = pulse.expected_pulse(energy)
    np.random.seed(17)
    sampled = pulse.sample_pulse(int(energy)).astype(float)
    assert expected.shape == sampled.shape
    np.testing.assert_allclose(expected.sum(), energy)
    # Poisson-like scatter of each sampled value about its expectation
    scatter = (sampled - expected) / np.sqrt(expected + 1)
    assert np.abs(scatter).max() < 6
    assert abs(scatter.mean()) < 0.05
    if kind != "two_dimensional":
        arrival = _channel_centroids(expected)
        delays = arrival - arrival[np.argmax(chan_freqs)]
        np.testing.assert_allclose(delays, _exact_delays(chan_freqs), atol=1e-3)


class TestRng:
    """
    The rng argument: a seed or Generator makes results reproducible without
    touching numpy's global random state; None still uses that state.
    """

    def setup_class(self):
        _, common = _dispersion_common(True, nchans=16)
        self.pulse = create.GaussPulse(
            relative_intensities=1,
            sigma_times=2 * 256e-6,
            sigma_freqs=300.0,
            center_freqs=1440.0,
            pulse_thetas=0,
            offsets=0,
            **common,
        )

    def test_sample_pulse(self):
        """
        Same seed, same pulse, whatever the global state; None follows the
        global seed as before.
        """
        np.random.seed(1)
        first = self.pulse.sample_pulse(5000, rng=42)
        np.random.seed(2)
        second = self.pulse.sample_pulse(5000, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        assert not np.array_equal(first, self.pulse.sample_pulse(5000, rng=43))
        np.random.seed(9)
        legacy_a = self.pulse.sample_pulse(5000)
        np.random.seed(9)
        legacy_b = self.pulse.sample_pulse(5000, rng=None)
        np.testing.assert_array_equal(legacy_a, legacy_b)

    @staticmethod
    def test_other_random_functions():
        """
        The location samplers and noise cloners take rng too.
        """
        calls = [
            lambda rng: create.uniform_locations(0, 100, 50, rng=rng),
            lambda rng: create.gauss_with_tail_locations(
                0.1, 1024, 20, 50, back_end="cdf", rng=rng
            ),
            lambda rng: create.gauss_with_tail_locations(
                0.1, 1024, 20, 20, back_end="rvs", rng=rng
            ),
            lambda rng: create.dynamic_from_statistics(
                np.full(8, 20.0), np.full(8, 3.0), np.uint8, nsamps=64, rng=rng
            ),
            lambda rng: create.clone_spectra(
                create.dynamic_from_statistics(
                    np.full(8, 20.0), np.full(8, 3.0), np.uint8, nsamps=64, rng=0
                ),
                rng=rng,
            ),
            lambda rng: calculate.log_normal_from_stats(5e5, 5e4, 20, rng=rng),
        ]
        for call in calls:
            np.random.seed(1)
            first = call(7)
            np.random.seed(2)
            np.testing.assert_array_equal(first, call(np.random.default_rng(7)))
