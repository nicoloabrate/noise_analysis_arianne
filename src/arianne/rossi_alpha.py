"""
rossi_alpha.py

Rossi-alpha analysis layer for SCHMITT event data.

This module assumes the raw-data layer provides a SchmittEventData class with:
    - timestamps: raw integer DAQ timestamps
    - channels: channel labels
    - timestamp_unit: seconds per raw timestamp unit
    - get_channel_timestamps(channel, sort=True)
    - select_channels(...)

The analysis object does not modify the raw SchmittEventData object.

Main use
--------
from schmitt_event_data import SchmittEventData
from rossi_alpha import RossiAlphaAnalysis

raw = SchmittEventData.from_hdf5("run_001.h5")
clean = raw.remove_exact_duplicates()

rossi = RossiAlphaAnalysis(clean)

# Auto-Rossi on one or more channels summed together:
rossi.compute_auto(
    channels=[9],
    bin_width_s=1e-5,
    max_delay_s=0.1,
)

# Cross-Rossi, triggers from one channel group and associated events from another:
rossi.compute_cross(
    trigger_channels=[3],
    associated_channels=[9],
    bin_width_s=1e-5,
    max_delay_s=0.1,
)

# Fit histogram to A exp(-alpha tau) + B:
rossi.fit_exponential(fit_min_s=1e-4, fit_max_s=0.05)
print(rossi.fit_result)

# Save numerical results:
rossi.save_results_hdf5("rossi_results.h5")

Notes
-----
The implemented histogram is the standard time-difference histogram:
    tau = t_associated - t_trigger
for 0 < tau < max_delay_s.

For auto-Rossi, triggers and associated events are the same sorted event list,
and self-pairs are excluded by construction.

For cross-Rossi, triggers and associated events may come from different channel
sets. This is generally useful to reduce same-channel dead-time artifacts.

The histogram is not automatically normalized. For fitting alpha, the raw
histogram is often sufficient if the fitted model includes a constant background.
Normalization methods are provided separately to avoid hiding assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


# =============================================================================
# Optional numba kernels
# =============================================================================

if njit is not None:

    @njit(cache=True)
    def _auto_rossi_histogram_numba(
        trigger_timestamps: np.ndarray,
        bin_width_timestamps: int,
        max_delay_timestamps: int,
        n_bins: int,
    ) -> np.ndarray:
        hist = np.zeros(n_bins, dtype=np.int64)
        n = len(trigger_timestamps)

        for i in range(n):
            t0 = trigger_timestamps[i]
            j = i + 1
            while j < n:
                delay = trigger_timestamps[j] - t0
                if delay >= max_delay_timestamps:
                    break
                if delay > 0:
                    k = delay // bin_width_timestamps
                    if k < n_bins:
                        hist[k] += 1
                j += 1

        return hist


    @njit(cache=True)
    def _cross_rossi_histogram_numba(
        trigger_timestamps: np.ndarray,
        associated_timestamps: np.ndarray,
        bin_width_timestamps: int,
        max_delay_timestamps: int,
        n_bins: int,
    ) -> np.ndarray:
        hist = np.zeros(n_bins, dtype=np.int64)
        n_trigger = len(trigger_timestamps)
        n_associated = len(associated_timestamps)

        j0 = 0
        for i in range(n_trigger):
            t0 = trigger_timestamps[i]

            while j0 < n_associated and associated_timestamps[j0] <= t0:
                j0 += 1

            j = j0
            while j < n_associated:
                delay = associated_timestamps[j] - t0
                if delay >= max_delay_timestamps:
                    break
                if delay > 0:
                    k = delay // bin_width_timestamps
                    if k < n_bins:
                        hist[k] += 1
                j += 1

        return hist

else:
    _auto_rossi_histogram_numba = None
    _cross_rossi_histogram_numba = None


# =============================================================================
# Data classes for results
# =============================================================================

@dataclass(frozen=True)
class RossiFitResult:
    """Container for the exponential Rossi-alpha fit result."""

    model: str
    parameters: dict[str, float]
    covariance: Optional[np.ndarray]
    fit_min_s: Optional[float]
    fit_max_s: Optional[float]
    success: bool
    message: str = ""

    @property
    def alpha(self) -> float:
        return self.parameters["alpha"]

    @property
    def alpha_uncertainty(self) -> float:
        if self.covariance is None:
            return np.nan
        # Parameter order for exponential_background_model is A, alpha, B.
        if self.covariance.shape[0] < 2:
            return np.nan
        return float(np.sqrt(self.covariance[1, 1]))


@dataclass
class RossiAlphaAnalysis:
    """
    Rossi-alpha analysis object.

    Parameters
    ----------
    data:
        SchmittEventData-like object. The object is not modified.
    label:
        Optional analysis label for metadata and saved results.
    """

    data: Any
    label: str = "rossi_alpha"
    metadata: dict[str, Any] = field(default_factory=dict)

    # Computation settings/results
    mode: Optional[str] = None
    trigger_channels: Optional[list[int]] = None
    associated_channels: Optional[list[int]] = None
    bin_width_s: Optional[float] = None
    max_delay_s: Optional[float] = None
    bin_width_timestamps: Optional[int] = None
    max_delay_timestamps: Optional[int] = None
    delay_bin_edges_s: Optional[np.ndarray] = None
    delay_bin_centers_s: Optional[np.ndarray] = None
    histogram: Optional[np.ndarray] = None
    trigger_count: Optional[int] = None
    associated_count: Optional[int] = None
    fit_result: Optional[RossiFitResult] = None

    # -------------------------------------------------------------------------
    # Computation API
    # -------------------------------------------------------------------------

    def compute_auto(
        self,
        *,
        channels: Sequence[int],
        bin_width_s: float,
        max_delay_s: float,
        sort: bool = True,
        use_numba: bool = True,
    ) -> "RossiAlphaAnalysis":
        """
        Compute an auto-Rossi histogram using a selected set of channels.

        If multiple channels are provided, their events are merged and treated as
        a single event stream. Self-pairs are excluded by construction.

        Parameters
        ----------
        channels:
            Channels used both as trigger and associated events.
        bin_width_s:
            Histogram bin width in seconds.
        max_delay_s:
            Maximum positive delay included in the histogram.
        sort:
            Sort selected timestamps before building the histogram. Recommended.
        use_numba:
            Use numba kernel if available.
        """
        timestamps = self._collect_timestamps(channels, sort=sort)
        hist, edges_s, centers_s, bw_ts, md_ts = self._compute_auto_from_timestamps(
            timestamps,
            bin_width_s=bin_width_s,
            max_delay_s=max_delay_s,
            use_numba=use_numba,
        )

        self.mode = "auto"
        self.trigger_channels = [int(ch) for ch in channels]
        self.associated_channels = [int(ch) for ch in channels]
        self.bin_width_s = float(bin_width_s)
        self.max_delay_s = float(max_delay_s)
        self.bin_width_timestamps = int(bw_ts)
        self.max_delay_timestamps = int(md_ts)
        self.delay_bin_edges_s = edges_s
        self.delay_bin_centers_s = centers_s
        self.histogram = hist
        self.trigger_count = int(timestamps.size)
        self.associated_count = int(timestamps.size)
        self.fit_result = None

        return self

    def compute_cross(
        self,
        *,
        trigger_channels: Sequence[int],
        associated_channels: Sequence[int],
        bin_width_s: float,
        max_delay_s: float,
        sort: bool = True,
        use_numba: bool = True,
        max_triggers: Optional[int] = None,
        random_seed: Optional[int] = 12345,
        ) -> "RossiAlphaAnalysis":
        """
        Compute a cross-Rossi histogram.

        Parameters
        ----------
        trigger_channels:
            Channels providing trigger events t0.
        associated_channels:
            Channels providing associated events t > t0.
        bin_width_s:
            Histogram bin width in seconds.
        max_delay_s:
            Maximum positive delay included in the histogram.
        sort:
            Sort selected timestamps before building the histogram. Recommended.
        use_numba:
            Use numba kernel if available.
        """
        trigger_ts = self._collect_timestamps(trigger_channels, sort=sort)
        associated_ts = self._collect_timestamps(associated_channels, sort=sort)

        if max_triggers is not None and trigger_ts.size > max_triggers:
            rng = np.random.default_rng(random_seed)
            idx = rng.choice(trigger_ts.size, size=max_triggers, replace=False)
            trigger_ts = np.sort(trigger_ts[idx])

        hist, edges_s, centers_s, bw_ts, md_ts = self._compute_cross_from_timestamps(
            trigger_ts,
            associated_ts,
            bin_width_s=bin_width_s,
            max_delay_s=max_delay_s,
            use_numba=use_numba,
        )

        self.mode = "cross"
        self.trigger_channels = [int(ch) for ch in trigger_channels]
        self.associated_channels = [int(ch) for ch in associated_channels]
        self.bin_width_s = float(bin_width_s)
        self.max_delay_s = float(max_delay_s)
        self.bin_width_timestamps = int(bw_ts)
        self.max_delay_timestamps = int(md_ts)
        self.delay_bin_edges_s = edges_s
        self.delay_bin_centers_s = centers_s
        self.histogram = hist
        self.trigger_count = int(trigger_ts.size)
        self.associated_count = int(associated_ts.size)
        self.fit_result = None

        return self

    # -------------------------------------------------------------------------
    # Normalization / post-processing
    # -------------------------------------------------------------------------

    def normalized_per_trigger(self) -> np.ndarray:
        """
        Return histogram divided by the number of triggers and bin width.

        Units are approximately counts per trigger per second. This is not the
        only possible Rossi normalization, but it is a useful diagnostic.
        """
        self._require_histogram()
        if self.trigger_count is None or self.trigger_count <= 0:
            raise ValueError("trigger_count is not available or is zero")
        if self.bin_width_s is None:
            raise ValueError("bin_width_s is not available")
        return self.histogram.astype(np.float64) / (self.trigger_count * self.bin_width_s)

    def estimate_flat_background(
        self,
        *,
        tail_fraction: float = 0.2,
        use_normalized: bool = False,
    ) -> float:
        """
        Estimate a constant accidental background from the tail of the histogram.

        Parameters
        ----------
        tail_fraction:
            Fraction of final bins used for the estimate.
        use_normalized:
            If True, estimate background on normalized_per_trigger(); otherwise
            use raw histogram counts.
        """
        self._require_histogram()
        if not (0.0 < tail_fraction <= 1.0):
            raise ValueError("tail_fraction must be in (0, 1]")

        y = self.normalized_per_trigger() if use_normalized else self.histogram.astype(np.float64)
        n_tail = max(1, int(np.ceil(tail_fraction * y.size)))
        return float(np.mean(y[-n_tail:]))

    def background_subtracted(
        self,
        *,
        background: Optional[float] = None,
        tail_fraction: float = 0.2,
        use_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return delay centers and background-subtracted histogram.
        """
        self._require_histogram()
        y = self.normalized_per_trigger() if use_normalized else self.histogram.astype(np.float64)
        if background is None:
            background = self.estimate_flat_background(
                tail_fraction=tail_fraction,
                use_normalized=use_normalized,
            )
        return self.delay_bin_centers_s.copy(), y - background

    def rebin_histogram(
        self,
        new_bin_width_s: float,
        *,
        inplace: bool = False,
        keep_remainder: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Rebin the current Rossi histogram to a larger time bin width.

        Parameters
        ----------
        new_bin_width_s:
            Requested new histogram bin width in seconds. It must be greater
            than or equal to the bin width used to compute the current Rossi
            histogram.

            The requested value is converted to an integer number of DAQ
            timestamp units by rounding:

                new_bin_width_timestamps = round(new_bin_width_s / timestamp_unit)

            For count conservation without assumptions about the distribution
            inside an old bin, the new bin width must be an integer multiple of
            the original bin width.

        inplace:
            If False, return the rebinned arrays without modifying the object.
            If True, replace this object's histogram and delay axis with the
            rebinned version and clear any existing fit result.

        keep_remainder:
            If False, discard final bins when the number of old bins is not an
            exact multiple of the rebinning factor.

            If True, keep a final partial bin. Its width may be smaller than
            new_bin_width_s.

        Returns
        -------
        delay_bin_centers_s:
            Rebinned bin centers in seconds.

        histogram:
            Rebinned histogram counts. Counts are summed, not averaged.

        delay_bin_edges_s:
            Rebinned bin edges in seconds.

        Notes
        -----
        Rebinning conserves the total number of counts only when no bins are
        discarded. With keep_remainder=False, final leftover bins are trimmed.
        With keep_remainder=True, all counts are conserved, but the final bin can
        be narrower than the requested new_bin_width_s.
        """
        self._require_histogram()

        if new_bin_width_s <= 0:
            raise ValueError("new_bin_width_s must be positive")
        if self.bin_width_s is None or self.bin_width_timestamps is None:
            raise RuntimeError("Original histogram bin width is not available")
        if self.delay_bin_edges_s is None:
            raise RuntimeError("Original histogram bin edges are not available")

        timestamp_unit = float(self.data.timestamp_unit)
        old_bin_width_timestamps = int(self.bin_width_timestamps)
        new_bin_width_timestamps = int(round(new_bin_width_s / timestamp_unit))

        if new_bin_width_timestamps < 1:
            raise ValueError(
                "new_bin_width_s is smaller than one DAQ timestamp unit; "
                f"timestamp_unit={timestamp_unit:g} s"
            )

        if new_bin_width_timestamps < old_bin_width_timestamps:
            raise ValueError(
                "new_bin_width_s must be greater than or equal to the original "
                f"bin width. Original bin width is {self.bin_width_s:g} s."
            )

        if new_bin_width_timestamps % old_bin_width_timestamps != 0:
            effective_new_bin_width_s = new_bin_width_timestamps * timestamp_unit
            old_bin_width_s = old_bin_width_timestamps * timestamp_unit
            raise ValueError(
                "new_bin_width_s must correspond to an integer multiple of the "
                "original histogram bin width to conserve counts exactly. "
                f"Requested effective dt = {effective_new_bin_width_s:g} s, "
                f"original dt = {old_bin_width_s:g} s."
            )

        factor = new_bin_width_timestamps // old_bin_width_timestamps

        if factor == 1:
            centers = self.delay_bin_centers_s.copy()
            hist = self.histogram.copy()
            edges = self.delay_bin_edges_s.copy()
        else:
            hist_old = np.asarray(self.histogram)
            edges_old = np.asarray(self.delay_bin_edges_s, dtype=np.float64)
            n_old = hist_old.size

            if keep_remainder:
                hist_groups = []
                edges_list = [float(edges_old[0])]

                for i0 in range(0, n_old, factor):
                    i1 = min(i0 + factor, n_old)
                    hist_groups.append(hist_old[i0:i1].sum())
                    edges_list.append(float(edges_old[i1]))

                hist = np.asarray(hist_groups, dtype=hist_old.dtype)
                edges = np.asarray(edges_list, dtype=np.float64)
            else:
                n_use = (n_old // factor) * factor
                if n_use == 0:
                    raise ValueError(
                        "Rebinning factor is larger than the number of histogram bins. "
                        "Use keep_remainder=True or choose a smaller new_bin_width_s."
                    )

                hist_use = hist_old[:n_use]
                hist = hist_use.reshape(-1, factor).sum(axis=1)
                edges = edges_old[0:n_use + 1:factor]

                if edges.size != hist.size + 1:
                    edges = np.append(edges, edges_old[n_use])

            centers = 0.5 * (edges[:-1] + edges[1:])

        if inplace:
            self.histogram = hist
            self.delay_bin_edges_s = edges
            self.delay_bin_centers_s = centers
            self.bin_width_timestamps = int(new_bin_width_timestamps)
            self.bin_width_s = float(new_bin_width_timestamps * timestamp_unit)
            self.max_delay_s = float(edges[-1])
            self.max_delay_timestamps = int(round(edges[-1] / timestamp_unit))
            self.fit_result = None

        return centers, hist, edges
    # -------------------------------------------------------------------------
    # Fitting
    # -------------------------------------------------------------------------

    def fit_exponential(
        self,
        *,
        fit_min_s: Optional[float] = None,
        fit_max_s: Optional[float] = None,
        use_normalized: bool = False,
        subtract_background: bool = False,
        background: Optional[float] = None,
        tail_fraction: float = 0.2,
        initial_alpha: Optional[float] = None,
        weighted: bool = True,
    ) -> RossiFitResult:
        """
        Fit the Rossi histogram.

        Default model:
            y(tau) = A * exp(-alpha * tau) + B

        If subtract_background=True, the fitted model becomes:
            y(tau) = A * exp(-alpha * tau)

        Parameters
        ----------
        fit_min_s, fit_max_s:
            Optional fit range.
        use_normalized:
            Fit normalized_per_trigger() instead of raw histogram counts.
        subtract_background:
            Subtract a fixed background before fitting. If False, the background
            B is fitted as a free parameter.
        background:
            Fixed background value used if subtract_background=True. If None,
            it is estimated from the histogram tail.
        tail_fraction:
            Tail fraction used for background estimation.
        initial_alpha:
            Optional initial alpha guess in s^-1.
        weighted:
            Use approximate Poisson weights. For normalized data, weights are
            propagated from raw counts.
        """
        self._require_histogram()

        try:
            from scipy.optimize import curve_fit
        except ImportError as exc:  # pragma: no cover
            raise ImportError("scipy is required for fitting. Install it with: pip install scipy") from exc

        tau = self.delay_bin_centers_s.astype(np.float64)
        y_raw = self.histogram.astype(np.float64)

        if use_normalized:
            y = self.normalized_per_trigger()
            scale = 1.0 / (self.trigger_count * self.bin_width_s)
        else:
            y = y_raw.copy()
            scale = 1.0

        mask = np.isfinite(tau) & np.isfinite(y)
        if fit_min_s is not None:
            mask &= tau >= fit_min_s
        if fit_max_s is not None:
            mask &= tau <= fit_max_s

        # Empty or negative bins can break log-like behavior and weights. They
        # are not excluded by default if fitting with a background, but exact
        # zero-count bins carry little information for Poisson-weighted fits.
        if weighted:
            mask &= y_raw > 0

        tau_fit = tau[mask]
        y_fit = y[mask]
        y_raw_fit = y_raw[mask]

        if tau_fit.size < 3:
            raise ValueError("Not enough points in the selected fit range")

        if subtract_background:
            if background is None:
                background = self.estimate_flat_background(
                    tail_fraction=tail_fraction,
                    use_normalized=use_normalized,
                )
            y_fit = y_fit - background
            positive = y_fit > 0
            tau_fit = tau_fit[positive]
            y_fit = y_fit[positive]
            y_raw_fit = y_raw_fit[positive]
            if tau_fit.size < 2:
                raise ValueError("Not enough positive points after background subtraction")

            p0 = self._initial_guess_background_subtracted(tau_fit, y_fit, initial_alpha)
            sigma = None
            if weighted:
                # Raw Poisson sigma propagated to selected y scale.
                sigma = np.sqrt(np.maximum(y_raw_fit, 1.0)) * scale
                sigma = sigma[positive] if sigma.size != y_fit.size else sigma

            popt, pcov = curve_fit(
                exponential_model,
                tau_fit,
                y_fit,
                p0=p0,
                sigma=sigma,
                absolute_sigma=False,
                bounds=([0.0, 0.0], [np.inf, np.inf]),
                maxfev=20000,
            )
            result = RossiFitResult(
                model="A * exp(-alpha * tau), fixed background subtracted",
                parameters={
                    "A": float(popt[0]),
                    "alpha": float(popt[1]),
                    "B": float(background),
                },
                covariance=pcov,
                fit_min_s=fit_min_s,
                fit_max_s=fit_max_s,
                success=True,
                message="background was fixed/subtracted before fitting",
            )
        else:
            p0 = self._initial_guess_with_background(tau_fit, y_fit, initial_alpha)
            sigma = None
            if weighted:
                sigma = np.sqrt(np.maximum(y_raw_fit, 1.0)) * scale

            popt, pcov = curve_fit(
                exponential_background_model,
                tau_fit,
                y_fit,
                p0=p0,
                sigma=sigma,
                absolute_sigma=False,
                bounds=([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf]),
                maxfev=20000,
            )
            result = RossiFitResult(
                model="A * exp(-alpha * tau) + B",
                parameters={
                    "A": float(popt[0]),
                    "alpha": float(popt[1]),
                    "B": float(popt[2]),
                },
                covariance=pcov,
                fit_min_s=fit_min_s,
                fit_max_s=fit_max_s,
                success=True,
                message="",
            )

        self.fit_result = result
        return result

    # -------------------------------------------------------------------------
    # Saving results
    # -------------------------------------------------------------------------

    def save_results_hdf5(
        self,
        filename: str | Path,
        *,
        overwrite: bool = True,
    ) -> None:
        """
        Save Rossi-alpha numerical results to HDF5.

        This stores only the analysis results, not the raw event data.
        """
        self._require_histogram()
        if h5py is None:
            raise ImportError("h5py is required to save HDF5 results. Install it with: pip install h5py")

        path = Path(filename)
        mode = "w" if overwrite else "x"

        with h5py.File(path, mode) as h5:
            h5.attrs["format"] = "ROSSI_ALPHA_RESULTS"
            h5.attrs["version"] = "0.1"
            h5.attrs["label"] = self.label
            h5.attrs["mode"] = self.mode if self.mode is not None else ""
            h5.attrs["bin_width_s"] = self.bin_width_s
            h5.attrs["max_delay_s"] = self.max_delay_s
            h5.attrs["bin_width_timestamps"] = self.bin_width_timestamps
            h5.attrs["max_delay_timestamps"] = self.max_delay_timestamps
            h5.attrs["trigger_count"] = self.trigger_count
            h5.attrs["associated_count"] = self.associated_count

            if self.trigger_channels is not None:
                h5.attrs["trigger_channels"] = self.trigger_channels
            if self.associated_channels is not None:
                h5.attrs["associated_channels"] = self.associated_channels

            h5.create_dataset("delay_bin_edges_s", data=self.delay_bin_edges_s)
            h5.create_dataset("delay_bin_centers_s", data=self.delay_bin_centers_s)
            h5.create_dataset("histogram", data=self.histogram)
            h5.create_dataset("normalized_per_trigger", data=self.normalized_per_trigger())

            if self.fit_result is not None:
                fit = h5.create_group("fit")
                fit.attrs["model"] = self.fit_result.model
                fit.attrs["success"] = self.fit_result.success
                fit.attrs["message"] = self.fit_result.message
                fit.attrs["fit_min_s"] = self.fit_result.fit_min_s if self.fit_result.fit_min_s is not None else np.nan
                fit.attrs["fit_max_s"] = self.fit_result.fit_max_s if self.fit_result.fit_max_s is not None else np.nan
                for key, value in self.fit_result.parameters.items():
                    fit.attrs[key] = value
                if self.fit_result.covariance is not None:
                    fit.create_dataset("covariance", data=self.fit_result.covariance)

    # -------------------------------------------------------------------------
    # Convenience accessors
    # -------------------------------------------------------------------------

    def result_table(self) -> dict[str, Any]:
        """
        Return a compact dictionary with computation and fit results.
        """
        self._require_histogram()
        out: dict[str, Any] = {
            "mode": self.mode,
            "trigger_channels": self.trigger_channels,
            "associated_channels": self.associated_channels,
            "bin_width_s": self.bin_width_s,
            "max_delay_s": self.max_delay_s,
            "trigger_count": self.trigger_count,
            "associated_count": self.associated_count,
            "histogram_sum": int(np.sum(self.histogram)),
            "background_tail_20_percent_raw": self.estimate_flat_background(tail_fraction=0.2),
        }
        if self.fit_result is not None:
            out.update({
                "fit_model": self.fit_result.model,
                "alpha_s_inv": self.fit_result.alpha,
                "alpha_uncertainty_s_inv": self.fit_result.alpha_uncertainty,
                "A": self.fit_result.parameters.get("A", np.nan),
                "B": self.fit_result.parameters.get("B", np.nan),
            })
        return out

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _collect_timestamps(self, channels: Sequence[int], *, sort: bool = True) -> np.ndarray:
        """
        Collect raw integer timestamps for one or more channels.
        """
        if len(channels) == 0:
            raise ValueError("At least one channel must be provided")

        chunks: list[np.ndarray] = []
        for ch in channels:
            if hasattr(self.data, "get_channel_timestamps"):
                ts = self.data.get_channel_timestamps(int(ch), sort=False)
            else:
                mask = np.asarray(self.data.channels) == int(ch)
                ts = np.asarray(self.data.timestamps)[mask]
            chunks.append(np.asarray(ts, dtype=np.uint64))

        if not chunks:
            out = np.array([], dtype=np.uint64)
        else:
            out = np.concatenate(chunks)

        if sort:
            out = np.sort(out)
        return out

    def _compute_auto_from_timestamps(
        self,
        timestamps: np.ndarray,
        *,
        bin_width_s: float,
        max_delay_s: float,
        use_numba: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        timestamps = np.asarray(timestamps, dtype=np.uint64)
        bin_width_ts, max_delay_ts, n_bins = self._time_parameters_to_timestamp_units(
            bin_width_s,
            max_delay_s,
        )

        if timestamps.size == 0:
            hist = np.zeros(n_bins, dtype=np.int64)
        elif use_numba and _auto_rossi_histogram_numba is not None:
            hist = _auto_rossi_histogram_numba(
                timestamps,
                bin_width_ts,
                max_delay_ts,
                n_bins,
            )
        else:
            hist = _auto_rossi_histogram_python(
                timestamps,
                bin_width_ts,
                max_delay_ts,
                n_bins,
            )

        edges_s, centers_s = self._make_delay_axis(bin_width_ts, n_bins)
        return hist, edges_s, centers_s, bin_width_ts, max_delay_ts

    def _compute_cross_from_timestamps(
        self,
        trigger_timestamps: np.ndarray,
        associated_timestamps: np.ndarray,
        *,
        bin_width_s: float,
        max_delay_s: float,
        use_numba: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        trigger_timestamps = np.asarray(trigger_timestamps, dtype=np.uint64)
        associated_timestamps = np.asarray(associated_timestamps, dtype=np.uint64)
        bin_width_ts, max_delay_ts, n_bins = self._time_parameters_to_timestamp_units(
            bin_width_s,
            max_delay_s,
        )

        if trigger_timestamps.size == 0 or associated_timestamps.size == 0:
            hist = np.zeros(n_bins, dtype=np.int64)
        elif use_numba and _cross_rossi_histogram_numba is not None:
            hist = _cross_rossi_histogram_numba(
                trigger_timestamps,
                associated_timestamps,
                bin_width_ts,
                max_delay_ts,
                n_bins,
            )
        else:
            hist = _cross_rossi_histogram_python(
                trigger_timestamps,
                associated_timestamps,
                bin_width_ts,
                max_delay_ts,
                n_bins,
            )

        edges_s, centers_s = self._make_delay_axis(bin_width_ts, n_bins)
        return hist, edges_s, centers_s, bin_width_ts, max_delay_ts

    def _time_parameters_to_timestamp_units(
        self,
        bin_width_s: float,
        max_delay_s: float,
    ) -> tuple[int, int, int]:
        if bin_width_s <= 0:
            raise ValueError("bin_width_s must be positive")
        if max_delay_s <= 0:
            raise ValueError("max_delay_s must be positive")
        if max_delay_s <= bin_width_s:
            raise ValueError("max_delay_s must be larger than bin_width_s")

        timestamp_unit = float(self.data.timestamp_unit)
        bin_width_ts = int(round(bin_width_s / timestamp_unit))
        max_delay_ts = int(round(max_delay_s / timestamp_unit))

        if bin_width_ts < 1:
            raise ValueError(
                "bin_width_s is smaller than one DAQ timestamp unit; "
                f"timestamp_unit={timestamp_unit:g} s"
            )
        if max_delay_ts <= bin_width_ts:
            raise ValueError("max_delay_s corresponds to too few timestamp units")

        n_bins = int(np.ceil(max_delay_ts / bin_width_ts))
        return bin_width_ts, max_delay_ts, n_bins

    def _make_delay_axis(self, bin_width_ts: int, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
        edges_ts = np.arange(n_bins + 1, dtype=np.float64) * bin_width_ts
        edges_s = edges_ts * float(self.data.timestamp_unit)
        centers_s = 0.5 * (edges_s[:-1] + edges_s[1:])
        return edges_s, centers_s

    def _initial_guess_with_background(
        self,
        tau: np.ndarray,
        y: np.ndarray,
        initial_alpha: Optional[float],
    ) -> list[float]:
        B0 = float(np.median(y[-max(3, y.size // 5):]))
        A0 = float(max(y[0] - B0, np.finfo(float).eps))
        alpha0 = float(initial_alpha) if initial_alpha is not None else _estimate_alpha_initial(tau, y, B0)
        return [A0, alpha0, max(B0, 0.0)]

    def _initial_guess_background_subtracted(
        self,
        tau: np.ndarray,
        y: np.ndarray,
        initial_alpha: Optional[float],
    ) -> list[float]:
        A0 = float(max(y[0], np.finfo(float).eps))
        alpha0 = float(initial_alpha) if initial_alpha is not None else _estimate_alpha_initial(tau, y, 0.0)
        return [A0, alpha0]

    def _require_histogram(self) -> None:
        if self.histogram is None or self.delay_bin_centers_s is None:
            raise RuntimeError("No Rossi histogram has been computed yet")


# =============================================================================
# Pure Python fallback kernels
# =============================================================================

def _auto_rossi_histogram_python(
    timestamps: np.ndarray,
    bin_width_timestamps: int,
    max_delay_timestamps: int,
    n_bins: int,
) -> np.ndarray:
    hist = np.zeros(n_bins, dtype=np.int64)
    n = len(timestamps)

    for i in range(n):
        t0 = timestamps[i]
        j = i + 1
        while j < n:
            delay = int(timestamps[j] - t0)
            if delay >= max_delay_timestamps:
                break
            if delay > 0:
                k = delay // bin_width_timestamps
                if k < n_bins:
                    hist[k] += 1
            j += 1

    return hist


def _cross_rossi_histogram_python(
    trigger_timestamps: np.ndarray,
    associated_timestamps: np.ndarray,
    bin_width_timestamps: int,
    max_delay_timestamps: int,
    n_bins: int,
) -> np.ndarray:
    hist = np.zeros(n_bins, dtype=np.int64)
    j0 = 0
    n_associated = len(associated_timestamps)

    for t0 in trigger_timestamps:
        while j0 < n_associated and associated_timestamps[j0] <= t0:
            j0 += 1

        j = j0
        while j < n_associated:
            delay = int(associated_timestamps[j] - t0)
            if delay >= max_delay_timestamps:
                break
            if delay > 0:
                k = delay // bin_width_timestamps
                if k < n_bins:
                    hist[k] += 1
            j += 1

    return hist


# =============================================================================
# Fit models
# =============================================================================

def exponential_background_model(tau: np.ndarray, A: float, alpha: float, B: float) -> np.ndarray:
    """Rossi-alpha model: A exp(-alpha tau) + B."""
    return A * np.exp(-alpha * tau) + B


def exponential_model(tau: np.ndarray, A: float, alpha: float) -> np.ndarray:
    """Background-subtracted Rossi-alpha model: A exp(-alpha tau)."""
    return A * np.exp(-alpha * tau)


def _estimate_alpha_initial(tau: np.ndarray, y: np.ndarray, background: float) -> float:
    """
    Crude initial alpha estimate from a log-linear slope.
    """
    y_sub = y - background
    mask = np.isfinite(tau) & np.isfinite(y_sub) & (y_sub > 0)

    if np.count_nonzero(mask) < 3:
        return 100.0

    tau_m = tau[mask]
    log_y = np.log(y_sub[mask])

    # Use the first half of usable points to avoid fitting pure tail noise.
    n = max(3, tau_m.size // 2)
    tau_fit = tau_m[:n]
    log_fit = log_y[:n]

    try:
        slope, _ = np.polyfit(tau_fit, log_fit, deg=1)
    except Exception:
        return 100.0

    alpha = -float(slope)
    if not np.isfinite(alpha) or alpha <= 0:
        return 100.0
    return alpha
