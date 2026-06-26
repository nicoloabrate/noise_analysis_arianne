"""
cohn_alpha.py

Cohn-alpha / frequency-domain neutron-noise analysis for SCHMITT event data.

Workflow
--------
    SchmittEventData timestamps
        -> MCS count time series
        -> APSD and/or CPSD
        -> Lorentzian-like Cohn-alpha fit

Supported analyses
------------------
    - APSD: auto power spectral density of one detector/channel or a sum of channels
    - CPSD: cross power spectral density between two channels or two channel sums
    - coherence and phase for cross-channel diagnostics
    - Lorentzian-like fit:

        P(f) = A / [1 + (2*pi*f/alpha)^2] + C

Notes
-----
For CPSD, the spectrum is complex. This module stores magnitude, real part,
imaginary part, phase, and coherence. The fit can be applied to the magnitude,
real part, or imaginary part, but the simple positive Lorentzian model is usually
most robust on APSD or CPSD magnitude as a first diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


@dataclass(frozen=True)
class CohnFitResult:
    """Container for Lorentzian PSD/CPSD fit results."""

    spectrum_key: str
    component: str
    model: str
    parameters: dict[str, float]
    covariance: Optional[np.ndarray]
    f_min_hz: Optional[float]
    f_max_hz: Optional[float]
    success: bool
    message: str = ""

    @property
    def alpha(self) -> float:
        return self.parameters["alpha"]

    @property
    def alpha_uncertainty(self) -> float:
        if self.covariance is None or self.covariance.shape[0] < 2:
            return np.nan
        # Parameter order: A, alpha, C.
        return float(np.sqrt(self.covariance[1, 1]))


@dataclass
class CohnAlphaAnalysis:
    """
    Cohn-alpha / PSD analysis object.

    Parameters
    ----------
    data:
        SchmittEventData-like object. The object is not modified.
    label:
        Optional analysis label.
    """

    data: Any
    label: str = "cohn_alpha"
    metadata: dict[str, Any] = field(default_factory=dict)

    channels: Optional[list[int]] = None
    sampling_frequency_hz: Optional[float] = None
    bin_width_s: Optional[float] = None
    time_centers_s: Optional[np.ndarray] = None
    mcs: Optional[np.ndarray] = None
    channel_order: Optional[np.ndarray] = None
    t_start_s: Optional[float] = None
    t_stop_s: Optional[float] = None

    spectra: dict[str, dict[str, Any]] = field(default_factory=dict)
    fit_results: dict[str, CohnFitResult] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # MCS generation
    # ------------------------------------------------------------------

    def make_mcs(
        self,
        *,
        channels: Sequence[int],
        sampling_frequency_hz: float,
        t_start_s: Optional[float] = None,
        t_stop_s: Optional[float] = None,
        sort: bool = True,
    ) -> "CohnAlphaAnalysis":
        """
        Build a multichannel MCS count matrix from raw timestamps.

        Parameters
        ----------
        channels:
            Channels to include.
        sampling_frequency_hz:
            MCS sampling frequency Fs. Bin width is 1/Fs.
        t_start_s, t_stop_s:
            Optional time window in seconds.
        sort:
            Sort selected timestamps before binning. Recommended.
        """
        if sampling_frequency_hz <= 0:
            raise ValueError("sampling_frequency_hz must be positive")
        if len(channels) == 0:
            raise ValueError("At least one channel must be provided")

        timestamps, ch = self._collect_timestamps_and_channels(channels, sort=sort)
        if timestamps.size == 0:
            raise ValueError("No events found for selected channels")

        timestamp_unit = float(self.data.timestamp_unit)
        dt = 1.0 / float(sampling_frequency_hz)

        if t_start_s is None:
            t_start_s = float(timestamps.min() * timestamp_unit)
        if t_stop_s is None:
            t_stop_s = float(timestamps.max() * timestamp_unit)
        if t_stop_s <= t_start_s:
            raise ValueError("t_stop_s must be greater than t_start_s")

        edges = np.arange(t_start_s, t_stop_s + dt, dt, dtype=np.float64)
        if edges.size < 3:
            raise ValueError("Time window is too short for the requested sampling frequency")

        time_s = timestamps.astype(np.float64) * timestamp_unit
        channel_order = np.array([int(c) for c in channels], dtype=np.uint16)
        mcs = np.zeros((edges.size - 1, channel_order.size), dtype=np.int64)

        for j, channel in enumerate(channel_order):
            mask = ch == channel
            mcs[:, j], _ = np.histogram(time_s[mask], bins=edges)

        self.channels = [int(c) for c in channels]
        self.sampling_frequency_hz = float(sampling_frequency_hz)
        self.bin_width_s = dt
        self.time_centers_s = edges[:-1] + 0.5 * dt
        self.mcs = mcs
        self.channel_order = channel_order
        self.t_start_s = float(t_start_s)
        self.t_stop_s = float(t_stop_s)
        self.spectra = {}
        self.fit_results = {}

        return self

    def get_mcs_channel(self, channel: int, *, subtract_mean: bool = True) -> np.ndarray:
        """Return the MCS count sequence for one channel."""
        self._require_mcs()
        idx = self._channel_index(channel)
        x = self.mcs[:, idx].astype(np.float64)
        if subtract_mean:
            x = x - np.mean(x)
        return x

    def get_mcs_sum(self, channels: Optional[Sequence[int]] = None, *, subtract_mean: bool = True) -> np.ndarray:
        """Return the summed MCS count sequence for selected channels."""
        self._require_mcs()
        if channels is None:
            x = self.mcs.sum(axis=1).astype(np.float64)
        else:
            indices = [self._channel_index(ch) for ch in channels]
            x = self.mcs[:, indices].sum(axis=1).astype(np.float64)
        if subtract_mean:
            x = x - np.mean(x)
        return x

    # ------------------------------------------------------------------
    # APSD / CPSD
    # ------------------------------------------------------------------

    def compute_apsd(
        self,
        *,
        channel: Optional[int] = None,
        channels_sum: Optional[Sequence[int]] = None,
        nperseg: int = 4096,
        noverlap: Optional[int] = None,
        window: str = "hann",
        detrend: str = "constant",
        scaling: str = "density",
    ) -> str:
        """
        Compute an auto power spectral density.

        Use either channel=<int> for a single channel or channels_sum=[...] for
        a summed detector signal.

        Returns
        -------
        spectrum_key:
            Key under self.spectra.
        """
        self._require_mcs()
        from scipy.signal import welch

        if channel is None and channels_sum is None:
            raise ValueError("Provide either channel or channels_sum")
        if channel is not None and channels_sum is not None:
            raise ValueError("Provide only one of channel or channels_sum")

        if channel is not None:
            x = self.get_mcs_channel(channel, subtract_mean=True)
            key = f"APSD_{int(channel)}"
            source = {"type": "single_channel", "channel": int(channel)}
        else:
            x = self.get_mcs_sum(channels_sum, subtract_mean=True)
            ch_label = "_".join(str(int(c)) for c in channels_sum)
            key = f"APSD_sum_{ch_label}"
            source = {"type": "sum", "channels": [int(c) for c in channels_sum]}

        f, Pxx = welch(
            x,
            fs=self.sampling_frequency_hz,
            window=window,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend=detrend,
            scaling=scaling,
        )

        self.spectra[key] = {
            "kind": "APSD",
            "source": source,
            "frequency_hz": f,
            "spectrum": Pxx,
            "nperseg": int(nperseg),
            "noverlap": None if noverlap is None else int(noverlap),
            "window": window,
            "detrend": detrend,
            "scaling": scaling,
        }
        return key

    def compute_cpsd(
        self,
        *,
        channel_x: Optional[int] = None,
        channel_y: Optional[int] = None,
        channels_x_sum: Optional[Sequence[int]] = None,
        channels_y_sum: Optional[Sequence[int]] = None,
        nperseg: int = 4096,
        noverlap: Optional[int] = None,
        window: str = "hann",
        detrend: str = "constant",
        scaling: str = "density",
        compute_coherence: bool = True,
    ) -> str:
        """
        Compute a cross power spectral density.

        Inputs can be either single channels or sums of channels. Examples:
            compute_cpsd(channel_x=3, channel_y=9)
            compute_cpsd(channels_x_sum=[3,4], channels_y_sum=[9,10])

        Returns
        -------
        spectrum_key:
            Key under self.spectra.
        """
        self._require_mcs()
        from scipy.signal import csd, coherence

        x, source_x, label_x = self._make_signal_from_channel_args(channel_x, channels_x_sum, "x")
        y, source_y, label_y = self._make_signal_from_channel_args(channel_y, channels_y_sum, "y")

        f, Pxy = csd(
            x,
            y,
            fs=self.sampling_frequency_hz,
            window=window,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend=detrend,
            scaling=scaling,
        )

        key = f"CPSD_{label_x}_{label_y}"
        entry = {
            "kind": "CPSD",
            "source_x": source_x,
            "source_y": source_y,
            "frequency_hz": f,
            "spectrum": Pxy,
            "magnitude": np.abs(Pxy),
            "real": np.real(Pxy),
            "imag": np.imag(Pxy),
            "phase_rad": np.angle(Pxy),
            "nperseg": int(nperseg),
            "noverlap": None if noverlap is None else int(noverlap),
            "window": window,
            "detrend": detrend,
            "scaling": scaling,
        }

        if compute_coherence:
            fc, coh = coherence(
                x,
                y,
                fs=self.sampling_frequency_hz,
                window=window,
                nperseg=nperseg,
                noverlap=noverlap,
                detrend=detrend,
            )
            entry["coherence_frequency_hz"] = fc
            entry["coherence"] = coh

        self.spectra[key] = entry
        return key

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit_lorentzian(
        self,
        *,
        spectrum_key: str,
        component: str = "auto",
        f_min_hz: Optional[float] = None,
        f_max_hz: Optional[float] = None,
        initial_A: Optional[float] = None,
        initial_alpha: Optional[float] = None,
        initial_C: Optional[float] = None,
        weighted: bool = False,
    ) -> CohnFitResult:
        """
        Fit a Lorentzian-like PSD model.

        Parameters
        ----------
        spectrum_key:
            Key returned by compute_apsd or compute_cpsd.
        component:
            For APSD, use "auto". For CPSD, use one of "magnitude", "real",
            or "imag".
        f_min_hz, f_max_hz:
            Frequency fit range.
        weighted:
            Placeholder option. If True, approximate inverse-magnitude weights
            are used. For rigorous PSD uncertainty, use segment-level statistics.
        """
        if spectrum_key not in self.spectra:
            raise KeyError(f"Unknown spectrum_key {spectrum_key!r}")

        from scipy.optimize import curve_fit

        spec = self.spectra[spectrum_key]
        f = spec["frequency_hz"].astype(np.float64)

        if spec["kind"] == "APSD":
            y = np.asarray(spec["spectrum"], dtype=np.float64)
            fit_component = "auto"
        else:
            if component not in {"magnitude", "real", "imag"}:
                raise ValueError("For CPSD, component must be 'magnitude', 'real', or 'imag'")
            y = np.asarray(spec[component], dtype=np.float64)
            fit_component = component

        if np.any(y < 0) and fit_component in {"real", "imag"}:
            raise ValueError(
                f"Selected CPSD component {fit_component!r} contains negative values. "
                "Use component='magnitude' or implement a signed model."
            )

        mask = np.isfinite(f) & np.isfinite(y)
        mask &= f > 0.0
        if f_min_hz is not None:
            mask &= f >= f_min_hz
        if f_max_hz is not None:
            mask &= f <= f_max_hz

        f_fit = f[mask]
        y_fit = y[mask]
        if f_fit.size < 4:
            raise ValueError("Not enough frequency points in the selected fit range")

        if initial_C is None:
            tail = y_fit[-max(3, y_fit.size // 5):]
            initial_C = float(np.median(tail))
            if not np.isfinite(initial_C) or initial_C < 0:
                initial_C = 0.0

        if initial_A is None:
            initial_A = float(max(np.nanmax(y_fit) - initial_C, np.finfo(float).eps))

        if initial_alpha is None:
            initial_alpha = _estimate_alpha_initial_from_lorentzian(f_fit, y_fit, initial_A, initial_C)

        sigma = None
        if weighted:
            sigma = np.maximum(np.abs(y_fit), np.finfo(float).eps)

        popt, pcov = curve_fit(
            lorentzian_psd_model,
            f_fit,
            y_fit,
            p0=[initial_A, initial_alpha, initial_C],
            sigma=sigma,
            absolute_sigma=False,
            bounds=([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf]),
            maxfev=20000,
        )

        result = CohnFitResult(
            spectrum_key=spectrum_key,
            component=fit_component,
            model="A / [1 + (2*pi*f/alpha)^2] + C",
            parameters={
                "A": float(popt[0]),
                "alpha": float(popt[1]),
                "C": float(popt[2]),
            },
            covariance=pcov,
            f_min_hz=f_min_hz,
            f_max_hz=f_max_hz,
            success=True,
        )
        self.fit_results[f"{spectrum_key}:{fit_component}"] = result
        return result

    # ------------------------------------------------------------------
    # Result access and saving
    # ------------------------------------------------------------------

    def get_spectrum(self, spectrum_key: str, component: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """Return frequency and selected spectrum component."""
        if spectrum_key not in self.spectra:
            raise KeyError(f"Unknown spectrum_key {spectrum_key!r}")
        spec = self.spectra[spectrum_key]
        f = spec["frequency_hz"]
        if spec["kind"] == "APSD":
            y = spec["spectrum"]
        else:
            if component == "auto":
                component = "magnitude"
            y = spec[component]
        return f.copy(), np.asarray(y).copy()

    def result_table(self) -> dict[str, Any]:
        """Return compact computation and fit summary."""
        self._require_mcs()
        out = {
            "channels": self.channels,
            "sampling_frequency_hz": self.sampling_frequency_hz,
            "bin_width_s": self.bin_width_s,
            "n_time_bins": int(self.mcs.shape[0]),
            "t_start_s": self.t_start_s,
            "t_stop_s": self.t_stop_s,
            "spectra": list(self.spectra.keys()),
            "fits": {},
        }
        for key, fit in self.fit_results.items():
            out["fits"][key] = {
                "alpha_s_inv": fit.alpha,
                "alpha_uncertainty_s_inv": fit.alpha_uncertainty,
                "A": fit.parameters["A"],
                "C": fit.parameters["C"],
                "component": fit.component,
            }
        return out

    def save_results_hdf5(self, filename: str | Path, *, overwrite: bool = True) -> None:
        """Save Cohn-alpha numerical results to HDF5."""
        self._require_mcs()
        if h5py is None:
            raise ImportError("h5py is required to save HDF5 results. Install it with: pip install h5py")

        path = Path(filename)
        mode = "w" if overwrite else "x"
        with h5py.File(path, mode) as h5:
            h5.attrs["format"] = "COHN_ALPHA_RESULTS"
            h5.attrs["version"] = "0.1"
            h5.attrs["label"] = self.label
            h5.attrs["sampling_frequency_hz"] = self.sampling_frequency_hz
            h5.attrs["bin_width_s"] = self.bin_width_s
            h5.attrs["t_start_s"] = self.t_start_s
            h5.attrs["t_stop_s"] = self.t_stop_s
            h5.attrs["channels"] = self.channels

            h5.create_dataset("time_centers_s", data=self.time_centers_s)
            h5.create_dataset("mcs", data=self.mcs, compression="gzip", compression_opts=4, shuffle=True)
            h5.create_dataset("channel_order", data=self.channel_order)

            spectra_group = h5.create_group("spectra")
            for key, spec in self.spectra.items():
                g = spectra_group.create_group(key)
                g.attrs["kind"] = spec["kind"]
                g.attrs["nperseg"] = spec["nperseg"]
                g.attrs["window"] = spec["window"]
                g.attrs["detrend"] = spec["detrend"]
                g.attrs["scaling"] = spec["scaling"]
                if spec.get("noverlap") is not None:
                    g.attrs["noverlap"] = spec["noverlap"]

                g.create_dataset("frequency_hz", data=spec["frequency_hz"])
                if spec["kind"] == "APSD":
                    g.create_dataset("spectrum", data=spec["spectrum"])
                else:
                    g.create_dataset("spectrum_real", data=np.real(spec["spectrum"]))
                    g.create_dataset("spectrum_imag", data=np.imag(spec["spectrum"]))
                    g.create_dataset("magnitude", data=spec["magnitude"])
                    g.create_dataset("real", data=spec["real"])
                    g.create_dataset("imag", data=spec["imag"])
                    g.create_dataset("phase_rad", data=spec["phase_rad"])
                    if "coherence" in spec:
                        g.create_dataset("coherence_frequency_hz", data=spec["coherence_frequency_hz"])
                        g.create_dataset("coherence", data=spec["coherence"])

            fits_group = h5.create_group("fits")
            for key, fit in self.fit_results.items():
                safe_key = key.replace(":", "__")
                g = fits_group.create_group(safe_key)
                g.attrs["spectrum_key"] = fit.spectrum_key
                g.attrs["component"] = fit.component
                g.attrs["model"] = fit.model
                g.attrs["success"] = fit.success
                g.attrs["message"] = fit.message
                g.attrs["f_min_hz"] = np.nan if fit.f_min_hz is None else fit.f_min_hz
                g.attrs["f_max_hz"] = np.nan if fit.f_max_hz is None else fit.f_max_hz
                for p, value in fit.parameters.items():
                    g.attrs[p] = value
                if fit.covariance is not None:
                    g.create_dataset("covariance", data=fit.covariance)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_timestamps_and_channels(self, channels: Sequence[int], *, sort: bool) -> tuple[np.ndarray, np.ndarray]:
        timestamps_chunks = []
        channel_chunks = []
        for channel in channels:
            if hasattr(self.data, "get_channel_timestamps"):
                ts = self.data.get_channel_timestamps(int(channel), sort=False)
            else:
                mask = np.asarray(self.data.channels) == int(channel)
                ts = np.asarray(self.data.timestamps)[mask]
            ts = np.asarray(ts, dtype=np.uint64)
            timestamps_chunks.append(ts)
            channel_chunks.append(np.full(ts.shape, int(channel), dtype=np.uint16))

        timestamps = np.concatenate(timestamps_chunks) if timestamps_chunks else np.array([], dtype=np.uint64)
        ch = np.concatenate(channel_chunks) if channel_chunks else np.array([], dtype=np.uint16)

        if sort and timestamps.size:
            order = np.argsort(timestamps, kind="mergesort")
            timestamps = timestamps[order]
            ch = ch[order]
        return timestamps, ch

    def _channel_index(self, channel: int) -> int:
        self._require_mcs()
        matches = np.flatnonzero(self.channel_order == int(channel))
        if matches.size == 0:
            raise ValueError(f"Channel {channel} is not present in the MCS data")
        return int(matches[0])

    def _make_signal_from_channel_args(
        self,
        channel: Optional[int],
        channels_sum: Optional[Sequence[int]],
        name: str,
    ) -> tuple[np.ndarray, dict[str, Any], str]:
        if channel is None and channels_sum is None:
            raise ValueError(f"Provide either channel_{name} or channels_{name}_sum")
        if channel is not None and channels_sum is not None:
            raise ValueError(f"Provide only one of channel_{name} or channels_{name}_sum")

        if channel is not None:
            x = self.get_mcs_channel(channel, subtract_mean=True)
            return x, {"type": "single_channel", "channel": int(channel)}, str(int(channel))

        x = self.get_mcs_sum(channels_sum, subtract_mean=True)
        label = "sum_" + "_".join(str(int(c)) for c in channels_sum)
        return x, {"type": "sum", "channels": [int(c) for c in channels_sum]}, label

    def _require_mcs(self) -> None:
        if self.mcs is None or self.time_centers_s is None or self.channel_order is None:
            raise RuntimeError("No MCS time series has been created yet. Call make_mcs() first.")


# =============================================================================
# Models and helper functions
# =============================================================================

def lorentzian_psd_model(f: np.ndarray, A: float, alpha: float, C: float) -> np.ndarray:
    """
    Lorentzian-like Cohn-alpha PSD model:
        P(f) = A / [1 + (2*pi*f/alpha)^2] + C
    """
    f = np.asarray(f, dtype=np.float64)
    return A / (1.0 + (2.0 * np.pi * f / alpha) ** 2) + C


def _estimate_alpha_initial_from_lorentzian(
    f: np.ndarray,
    y: np.ndarray,
    A0: float,
    C0: float,
) -> float:
    """
    Crude initial alpha estimate from approximate half-height frequency.

    If y - C falls to A/2 at f_half, then alpha approximately 2*pi*f_half.
    """
    y0 = y - C0
    if A0 <= 0 or y0.size < 3:
        return 100.0

    target = 0.5 * A0
    positive = np.isfinite(f) & np.isfinite(y0) & (f > 0)
    if np.count_nonzero(positive) < 3:
        return 100.0

    fp = f[positive]
    yp = y0[positive]
    idx = int(np.argmin(np.abs(yp - target)))
    alpha = 2.0 * np.pi * float(fp[idx])
    if not np.isfinite(alpha) or alpha <= 0:
        return 100.0
    return alpha
