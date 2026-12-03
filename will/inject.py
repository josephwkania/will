#!/usr/bin/env python3
"""
Pulse injection routines
"""

import logging
import queue
from typing import Union

import numpy as np
from rich.progress import track
from your import Writer, Your
from your.formats.filwriter import sigproc_object_from_writer

from .create import GaussPulse


# both these functions are complicated, but I don't have
# a straight forward way to simplify them
def inject_constant_into_file(  # noqa: max-complexity:30
    yr_input: Your,
    pulse: np.ndarray,
    start: float = 0,
    period: float = None,
    gulp: int = 2**16,
    out_fil: str = None,
    clip_powers: bool = True,
) -> Union[np.ndarray, None]:
    """
    Inject a (the same) pulse(s) into a file.

    Args:
        yr_input: `Your` object for file to inject pulse.

        pulse: 2D array that contains the pulse.

        start: Start sample of the pulse.

        period: Sample period of injected pulse (Optional).

        out_fil: Out filterbank, if None, returns array (Optional).

        clip_powers: Clip powers instead of wrap (Optional).

    Returns:
        None if out_fil, else dynamic spectra with injected pulse
    """
    nsamples, nchans = pulse.shape

    d_chan = yr_input.your_header.native_nchans
    if d_chan != nchans:
        raise RuntimeError(
            f"Mismatch in number of channels, pulse: {nchans}, data: {d_chan}"
        )

    if nsamples > gulp:
        raise RuntimeError(f"{gulp=} is not larger that {nsamples=}")

    if clip_powers:
        iinfo = np.iinfo(yr_input.your_header.dtype)
        dtype = np.uint64
    else:
        dtype = yr_input.your_header.dtype
        pulse = pulse.astype(dtype)

    if out_fil is None:
        array = np.zeros(
            (yr_input.your_header.nspectra, yr_input.your_header.nchans),
            dtype=yr_input.your_header.dtype,
        )
    else:
        wrt = Writer(yr_input, outname=out_fil)
        sigproc_obj = sigproc_object_from_writer(wrt)
        sigproc_obj.write_header(out_fil)

    if start < 0:
        raise NotImplementedError(f"Negative start values not supported, {start=}")
        # start_block = False
    # else:
    start_block = True

    for j in track(
        range(0, yr_input.your_header.nspectra, gulp),
        description="Injecting Pulses",
        transient=True,
        refresh_per_second=1,
    ):
        logging.debug("Adding pulse(s) to block starting at %i", j)
        chunk_end = j + gulp
        if chunk_end < yr_input.your_header.nspectra:
            data = yr_input.get_data(j, gulp)
        else:
            chunk_end = yr_input.your_header.nspectra  # - j
            data = yr_input.get_data(j, chunk_end)

        if clip_powers:
            data = data.astype(dtype)

        if not start_block:
            # Pulse comes from last section
            if period is not None:
                _start = start - period
            else:
                _start = start
            end = _start + nsamples
            while _start <= j <= end <= chunk_end:
                offset = np.around(_start).astype(int) - j + nsamples
                data[:offset] += pulse[-offset:]
                if period is not None:
                    _start -= period
                    end -= period
                else:
                    break

        while j <= start <= chunk_end:
            offset = np.around(start).astype(int) - j
            if chunk_end > start + nsamples:
                # pulse fits into chunk
                data[offset : offset + nsamples] += pulse

            else:
                # pulse tail is over end of black
                cut = chunk_end - np.around(start).astype(int)
                data[offset:] += pulse[:cut]
                start_block = False

            if period is not None:
                start += period
            else:
                break

        if clip_powers:
            # Clip to stop wrapping
            np.clip(data, iinfo.min, iinfo.max, out=data)

        data = data.astype(yr_input.your_header.dtype)

        if out_fil is None:
            array[j:chunk_end] = data
        else:
            sigproc_obj.append_spectra(data, out_fil)

    if out_fil is None:
        return array
    return None


def inject_distribution_into_file(  # noqa: max-complexity:30
    yr_input: Your,
    pulse_obj: GaussPulse,
    pulse_counts: np.ndarray,
    start: float = 0,
    period: float = None,
    gulp: int = 2**16,
    out_fil: str = None,
    clip_powers: bool = True,
    rng: Union[np.random.Generator, int, None] = None,
) -> Union[np.ndarray, None]:
    """
    Inject a pulse(s) into a file. From a given distributution.

    Args:
        yr_input: `Your` object for file to inject pulse.

        pulse_obj: Object that creates the pulses.

        pulse_counts: The number of samples for each pulse.

        start: Start sample of the pulse (Optional).

        period: Sample period of injected pulse (Optional).

        out_fil: Out filterbank, if None, returns array (Optional).

        clip_powers: Clip powers instead of wrap (Optional).

        rng: Random number generator: a numpy Generator, or a seed for
             one (Optional). None uses numpy's global random state.

    Returns:
        None if out_fil, else dynamic spectra with injected pulse
    """
    # create a pulse with one sample to check dims

    if clip_powers:
        iinfo = np.iinfo(yr_input.your_header.dtype)
        dtype = np.uint64
    else:
        dtype = yr_input.your_header.dtype

    rng = np.random.default_rng(rng) if isinstance(rng, int) else rng
    pulse = pulse_obj.sample_pulse(pulse_counts[0], dtype=dtype, rng=rng)
    nsamples, nchans = pulse.shape

    d_chan = yr_input.your_header.native_nchans
    if d_chan != nchans:
        raise RuntimeError(
            f"Mismatch in number of channels, pulse: {nchans}, data: {d_chan}"
        )

    if nsamples > 2 * gulp:
        raise RuntimeError(f"{gulp=} is not two times larger that {nsamples=}")

    if out_fil is None:
        array = np.zeros(
            (yr_input.your_header.nspectra, yr_input.your_header.nchans),
            dtype=yr_input.your_header.dtype,
        )
    else:
        wrt = Writer(yr_input, outname=out_fil)
        sigproc_obj = sigproc_object_from_writer(wrt)
        sigproc_obj.write_header(out_fil)

    if start < 0:
        raise NotImplementedError(f"Negative start values not supported, {start=}")
        # start_block = False
    # else:
    start_block = True
    # use a Lifo queue because the while loop counts backwards
    pulse_queue: queue.LifoQueue = queue.LifoQueue()
    pulse_num = 0
    for j in track(
        range(0, yr_input.your_header.nspectra, gulp),
        description="Injecting Pulses",
        transient=True,
        refresh_per_second=1,
    ):
        logging.debug("Adding pulse(s) to block starting at %i", j)
        chunk_end = j + gulp
        if chunk_end < yr_input.your_header.nspectra:
            data = yr_input.get_data(j, gulp)
        else:
            chunk_end = yr_input.your_header.nspectra  # - j
            data = yr_input.get_data(j, chunk_end)

        if clip_powers:
            data = data.astype(dtype)

        if not start_block:
            # Pulse comes from last section
            if period is not None:
                _start = start - period
            else:
                _start = start
            end = _start + nsamples
            while _start <= j <= end <= chunk_end:
                offset = np.around(_start).astype(int) - j + nsamples
                data[:offset] += pulse_queue.get()[-offset:]
                if period is not None:
                    _start -= period
                    end -= period
                else:
                    break

        while j <= start <= chunk_end:
            offset = np.around(start).astype(int) - j
            pulse = pulse_obj.sample_pulse(
                pulse_counts[pulse_num], dtype=dtype, rng=rng
            )
            pulse_num += 1
            if chunk_end > start + nsamples:
                # pulse fits into chunk
                data[offset : offset + nsamples] += pulse

            else:
                # pulse tail is over end of black
                cut = chunk_end - np.around(start).astype(int)
                data[offset:] += pulse[:cut]
                start_block = False
                pulse_queue.put(pulse)

            if period is not None:
                start += period
            else:
                break

        if clip_powers:
            # Clip to stop wrapping
            np.clip(data, iinfo.min, iinfo.max, out=data)

        data = data.astype(yr_input.your_header.dtype)

        if out_fil is None:
            array[j:chunk_end] = data
        else:
            sigproc_obj.append_spectra(data, out_fil)

    if out_fil is None:
        return array
    return None


def num_pulses(period: float, nspectra: int, start: int = 0) -> int:
    """
    Calculate the number of pulses needed for a chunk of data

    Args:
        period: Period of pulse.

        nspectra: Number of spectra in chunk.

        start: Start of first pulse (Optional).

    Returns:
        Number of pulses within a data chunk, including partial pulses.
    """
    window = nspectra - start
    npulses = np.ceil(window / period)
    return npulses.astype(int)
