#!/usr/bin/env python3
"""
Test Pulse creation routines.
"""

# Can't use inits with pytest, this error is unavoidable
# pylint: disable=W0201

import numpy as np
import pytest

from will import create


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

    assert kernels.shape == (int(np.ceil(8 * tau_nu.max())) + 1, nchans)
    np.testing.assert_allclose(kernels.sum(axis=0), 1)
    # after the first sample each kernel falls by exp(-1 / tau_nu) per sample
    np.testing.assert_allclose(-1 / np.log(kernels[2] / kernels[1]), tau_nu)
    np.testing.assert_allclose(-1 / np.log(kernels[6] / kernels[5]), tau_nu)
    # the tail starts at t = 0, the centre of sample 0, which holds half a sample of it
    np.testing.assert_allclose(
        kernels[0],
        (1 - np.exp(-0.5 / tau_nu)) / (1 - np.exp(-(len(kernels) - 0.5) / tau_nu)),
    )


def test_scatter_profile_short_tau():
    """
    A scattering time much shorter than a sample leaves the pulse in place,
    and tau=0 gives a delta function.
    """
    chans = np.linspace(1400, 960, 8)
    short = create.scatter_profile(chans, chans[4], 1e-3)
    np.testing.assert_allclose(short[0], 1)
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

    tau_nu = tau * (chan_freqs / chan_freqs[nchans // 2]) ** -4
    delay = centroid(scattered) - centroid(plain)
    np.testing.assert_allclose(delay, tau_nu, rtol=0.02, atol=0.05)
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

    np.testing.assert_allclose(centroid(scattered) - centroid(plain), tau, rtol=0.02)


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
