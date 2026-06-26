"""
feynman_alpha.py

Feynman-alpha analysis layer for SCHMITT event data.

This module assumes the raw-data layer provides a SchmittEventData class with:
    - timestamps: raw integer DAQ timestamps
    - channels: channel labels
    - timestamp_unit: seconds per raw timestamp unit
    - get_channel_timestamps(channel, sort=True)

The analysis object does not modify the raw SchmittEventData object.

Main use
--------
from schmitt_event_data import SchmittEventData
from feynman_alpha import FeynmanAlphaAnalysis

raw = SchmittEventData.from_hdf5("run_001.h5")
clean = raw.remove_exact_duplicates()

fey = FeynmanAlphaAnalysis(clean)
fey.compute(
    channels=[3, 9],
    gate_widths_s=np.logspace(-5, -1, 80),
)

fit = fey.fit_one_region(fit_min_s=1e-4, fit_max_s=0.05)
print(fit.alpha)

fey.save_results_hdf5("feynman_results.h5")

Definitions
-----------
For a gate width T, split the event stream into consecutive non-overlapping
counting gates and compute:

    Y(T) = Var(N_T) / E[N_T] - 1

where N_T is the number of detections in one gate.

The standard one-region model implemented here is:

    Y(T) = Yinf * [1 - (1 - exp(-alpha*T)) / (alpha*T)]

This module uses non-overlapping gates by default. The uncertainty estimate is a
simple first-order estimate based on the sample variance and mean; for final
experimental results, one may want block/bootstrap methods because Y(T) values
at different gate widths are not statistically independent.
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


# =============================================================================
# Result containers
# =============================================================================

@dataclass(frozen=True)
class FeynmanFitResult:
    """Container for Feynman-alpha fit results."""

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
        if self.covariance is None or self.covariance.shape[0] < 2:
            return np.nan
        # Parameter order for one_region_feynman_model is Yinf, alpha.
        return float(np.sqrt(self.covariance[1, 1]))

    @property
    def Yinf(self) -> float:
        return self.parameters["Yinf"]

    @property
    def Yinf_uncertainty(self) -> float:
        if self.covariance is None or self.covariance.shape[0] < 1:
            return np.nan
        return float(np.sqrt(self.covariance[0, 0]))


@dataclass
class FeynmanAlphaAnalysis:
    """
    Feynman-alpha analysis object.

    Parameters
    ----------
    data:
        SchmittEventData-like object. The object is not modified.
    label:
        Optional analysis label for metadata and saved results.
    """

    data: Any
    label: str = "feynman_alpha"
    metadata: dict[str, Any] = field(default_factory=dict)

    channels: Optional[list[int]] = None
    gate_widths_s: Optional[np.ndarray] = None
    y_values: Optional[np.ndarray] = None
    y_uncertainties: Optional[np.ndarray] = None
    mean_counts: Optional[np.ndarray] = None
    variances: Optional[np.ndarray] = None
    n_gates: Optional[np.ndarray] = None
    t_start_s: Optional[float] = None
    t_stop_s: Optional[float] = None
    fit_result: Optional[FeynmanFitResult] = None

    # -------------------------------------------------------------------------
    # Computation API
    # -------------------------------------------------------------------------

    def compute(
        self,
        *,
        channels: Sequence[int],
        gate_widths_s: Sequence[float],
        t_start_s: Optional[float] = None,
        t_stop_s: Optional[float] = None,
        sort: bool = True,
        require_integer_gate_in_timestamps: bool = True,
    ) -> "FeynmanAlphaAnalysis":
        """
        Compute the Feynman Y(T) curve for selected channels.

        Parameters
        ----------
        channels:
            Channels to combine into one event stream.
        gate_widths_s:
            Sequence of gate widths T, in seconds.
        t_start_s, t_stop_s:
            Optional time interval. If omitted, use min/max selected event time.
        sort:
            Sort selected timestamps before processing. Recommended.
        require_integer_gate_in_timestamps:
            If True, each gate width is rounded to an integer number of raw DAQ
            timestamp units and the effective gate width is used in outputs. This
            avoids sub-timestamp ambiguity.
        """
        timestamps = self._collect_timestamps(channels, sort=sort)
        if timestamps.size == 0:
            raise ValueError("No events found for the selected channels")

        gate_widths_s = np.asarray(gate_widths_s, dtype=np.float64)
        if gate_widths_s.ndim != 1 or gate_widths_s.size == 0:
            raise ValueError("gate_widths_s must be a non-empty one-dimensional sequence")
        if np.any(gate_widths_s <= 0):
            raise ValueError("All gate widths must be positive")

        timestamp_unit = float(self.data.timestamp_unit)

        if t_start_s is None:
            t_start_timestamp = int(timestamps.min())
        else:
            t_start_timestamp = int(np.ceil(t_start_s / timestamp_unit))

        if t_stop_s is None:
            t_stop_timestamp = int(timestamps.max())
        else:
            t_stop_timestamp = int(np.floor(t_stop_s / timestamp_unit))

        if t_stop_timestamp <= t_start_timestamp:
            raise ValueError("Invalid time interval: t_stop_s must be larger than t_start_s")

        # Restrict timestamps once to the chosen interval.
        mask = (timestamps >= t_start_timestamp) & (timestamps < t_stop_timestamp)
        timestamps = timestamps[mask]

        if timestamps.size == 0:
            raise ValueError("No selected events remain inside the requested time interval")

        y_values = np.empty(gate_widths_s.size, dtype=np.float64)
        y_unc = np.empty(gate_widths_s.size, dtype=np.float64)
        means = np.empty(gate_widths_s.size, dtype=np.float64)
        variances = np.empty(gate_widths_s.size, dtype=np.float64)
        n_gates = np.empty(gate_widths_s.size, dtype=np.int64)
        effective_gate_widths_s = np.empty(gate_widths_s.size, dtype=np.float64)

        for i, gate_s in enumerate(gate_widths_s):
            if require_integer_gate_in_timestamps:
                gate_timestamps = int(round(gate_s / timestamp_unit))
                if gate_timestamps < 1:
                    raise ValueError(
                        f"Gate width {gate_s:g} s is smaller than one timestamp unit "
                        f"({timestamp_unit:g} s)"
                    )
                effective_gate_s = gate_timestamps * timestamp_unit
            else:
                gate_timestamps = None
                effective_gate_s = float(gate_s)

            y, mean, var, yerr, ng = self._compute_single_gate_width(
                timestamps,
                gate_width_s=effective_gate_s,
                gate_width_timestamps=gate_timestamps,
                t_start_timestamp=t_start_timestamp,
                t_stop_timestamp=t_stop_timestamp,
            )

            effective_gate_widths_s[i] = effective_gate_s
            y_values[i] = y
            y_unc[i] = yerr
            means[i] = mean
            variances[i] = var
            n_gates[i] = ng

        self.channels = [int(ch) for ch in channels]
        self.gate_widths_s = effective_gate_widths_s
        self.y_values = y_values
        self.y_uncertainties = y_unc
        self.mean_counts = means
        self.variances = variances
        self.n_gates = n_gates
        self.t_start_s = t_start_timestamp * timestamp_unit
        self.t_stop_s = t_stop_timestamp * timestamp_unit
        self.fit_result = None

        return self

    def compute_from_mcs(
        self,
        counts: np.ndarray,
        *,
        base_bin_width_s: float,
        gate_widths_s: Sequence[float],
        channels: Optional[Sequence[int]] = None,
    ) -> "FeynmanAlphaAnalysis":
        """
        Compute Feynman Y(T) from an already binned count sequence.

        This is useful if an MCS time series has already been generated for PSD.
        Gate widths are implemented by summing consecutive base bins.

        Parameters
        ----------
        counts:
            One-dimensional count series. If a two-dimensional array is passed,
            columns are summed first.
        base_bin_width_s:
            Width of the input MCS bins.
        gate_widths_s:
            Desired Feynman gate widths. Each gate width is rounded to an integer
            number of base bins.
        channels:
            Optional channel labels for bookkeeping.
        """
        counts = np.asarray(counts)
        if counts.ndim == 2:
            counts_1d = counts.sum(axis=1)
        elif counts.ndim == 1:
            counts_1d = counts
        else:
            raise ValueError("counts must be a one-dimensional or two-dimensional array")

        if base_bin_width_s <= 0:
            raise ValueError("base_bin_width_s must be positive")

        gate_widths_s = np.asarray(gate_widths_s, dtype=np.float64)
        if np.any(gate_widths_s <= 0):
            raise ValueError("All gate widths must be positive")

        y_values = np.empty(gate_widths_s.size, dtype=np.float64)
        y_unc = np.empty(gate_widths_s.size, dtype=np.float64)
        means = np.empty(gate_widths_s.size, dtype=np.float64)
        variances = np.empty(gate_widths_s.size, dtype=np.float64)
        n_gates = np.empty(gate_widths_s.size, dtype=np.int64)
        effective_gate_widths_s = np.empty(gate_widths_s.size, dtype=np.float64)

        for i, gate_s in enumerate(gate_widths_s):
            n_base = int(round(gate_s / base_bin_width_s))
            if n_base < 1:
                raise ValueError("A requested gate width is smaller than one base MCS bin")
            effective_gate_s = n_base * base_bin_width_s

            n_complete = counts_1d.size // n_base
            if n_complete < 2:
                y_values[i] = np.nan
                y_unc[i] = np.nan
                means[i] = np.nan
                variances[i] = np.nan
                n_gates[i] = n_complete
                effective_gate_widths_s[i] = effective_gate_s
                continue

            trimmed = counts_1d[: n_complete * n_base]
            gate_counts = trimmed.reshape(n_complete, n_base).sum(axis=1)
            y, mean, var, yerr = _feynman_y_from_counts(gate_counts)

            y_values[i] = y
            y_unc[i] = yerr
            means[i] = mean
            variances[i] = var
            n_gates[i] = n_complete
            effective_gate_widths_s[i] = effective_gate_s

        self.channels = None if channels is None else [int(ch) for ch in channels]
        self.gate_widths_s = effective_gate_widths_s
        self.y_values = y_values
        self.y_uncertainties = y_unc
        self.mean_counts = means
        self.variances = variances
        self.n_gates = n_gates
        self.t_start_s = 0.0
        self.t_stop_s = counts_1d.size * base_bin_width_s
        self.fit_result = None

        return self

    # -------------------------------------------------------------------------
    # Fitting
    # -------------------------------------------------------------------------

    def fit_one_region(
        self,
        *,
        fit_min_s: Optional[float] = None,
        fit_max_s: Optional[float] = None,
        initial_Yinf: Optional[float] = None,
        initial_alpha: Optional[float] = None,
        weighted: bool = True,
    ) -> FeynmanFitResult:
        """
        Fit the one-region Feynman-alpha model:

            Y(T) = Yinf * [1 - (1 - exp(-alpha*T)) / (alpha*T)]

        Parameters
        ----------
        fit_min_s, fit_max_s:
            Optional fit range in gate width T.
        initial_Yinf, initial_alpha:
            Optional initial guesses.
        weighted:
            Use y_uncertainties as fit sigma where finite and positive.
        """
        self._require_curve()

        try:
            from scipy.optimize import curve_fit
        except ImportError as exc:  # pragma: no cover
            raise ImportError("scipy is required for fitting. Install it with: pip install scipy") from exc

        T = self.gate_widths_s.astype(np.float64)
        Y = self.y_values.astype(np.float64)
        Yerr = self.y_uncertainties.astype(np.float64)

        mask = np.isfinite(T) & np.isfinite(Y)
        if fit_min_s is not None:
            mask &= T >= fit_min_s
        if fit_max_s is not None:
            mask &= T <= fit_max_s

        if weighted:
            mask &= np.isfinite(Yerr) & (Yerr > 0)

        T_fit = T[mask]
        Y_fit = Y[mask]
        Yerr_fit = Yerr[mask]

        if T_fit.size < 3:
            raise ValueError("Not enough valid points in selected Feynman fit range")

        if initial_Yinf is None:
            initial_Yinf = float(np.nanmax(Y_fit)) if np.any(np.isfinite(Y_fit)) else 1.0
            if not np.isfinite(initial_Yinf) or initial_Yinf <= 0:
                initial_Yinf = 1.0

        if initial_alpha is None:
            initial_alpha = _estimate_alpha_initial_from_feynman(T_fit, Y_fit, initial_Yinf)

        sigma = Yerr_fit if weighted else None

        popt, pcov = curve_fit(
            one_region_feynman_model,
            T_fit,
            Y_fit,
            p0=[initial_Yinf, initial_alpha],
            sigma=sigma,
            absolute_sigma=False,
            bounds=([0.0, 0.0], [np.inf, np.inf]),
            maxfev=20000,
        )

        result = FeynmanFitResult(
            model="Yinf * [1 - (1 - exp(-alpha*T))/(alpha*T)]",
            parameters={
                "Yinf": float(popt[0]),
                "alpha": float(popt[1]),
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
    # Post-processing and diagnostics
    # -------------------------------------------------------------------------

    def result_table(self) -> dict[str, Any]:
        """Return compact computation and fit results."""
        self._require_curve()
        out: dict[str, Any] = {
            "channels": self.channels,
            "n_gate_widths": int(self.gate_widths_s.size),
            "gate_width_min_s": float(np.nanmin(self.gate_widths_s)),
            "gate_width_max_s": float(np.nanmax(self.gate_widths_s)),
            "t_start_s": self.t_start_s,
            "t_stop_s": self.t_stop_s,
            "Y_min": float(np.nanmin(self.y_values)),
            "Y_max": float(np.nanmax(self.y_values)),
        }
        if self.fit_result is not None:
            out.update({
                "fit_model": self.fit_result.model,
                "Yinf": self.fit_result.Yinf,
                "Yinf_uncertainty": self.fit_result.Yinf_uncertainty,
                "alpha_s_inv": self.fit_result.alpha,
                "alpha_uncertainty_s_inv": self.fit_result.alpha_uncertainty,
            })
        return out

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return gate widths, Y values, and Y uncertainties."""
        self._require_curve()
        return (
            self.gate_widths_s.copy(),
            self.y_values.copy(),
            self.y_uncertainties.copy(),
        )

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
        Save Feynman-alpha numerical results to HDF5.

        This stores only the analysis results, not the raw event data.
        """
        self._require_curve()
        if h5py is None:
            raise ImportError("h5py is required to save HDF5 results. Install it with: pip install h5py")

        path = Path(filename)
        mode = "w" if overwrite else "x"

        with h5py.File(path, mode) as h5:
            h5.attrs["format"] = "FEYNMAN_ALPHA_RESULTS"
            h5.attrs["version"] = "0.1"
            h5.attrs["label"] = self.label
            h5.attrs["t_start_s"] = np.nan if self.t_start_s is None else self.t_start_s
            h5.attrs["t_stop_s"] = np.nan if self.t_stop_s is None else self.t_stop_s
            if self.channels is not None:
                h5.attrs["channels"] = self.channels

            h5.create_dataset("gate_widths_s", data=self.gate_widths_s)
            h5.create_dataset("Y", data=self.y_values)
            h5.create_dataset("Y_uncertainty", data=self.y_uncertainties)
            h5.create_dataset("mean_counts", data=self.mean_counts)
            h5.create_dataset("variance_counts", data=self.variances)
            h5.create_dataset("n_gates", data=self.n_gates)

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
    # Internal helpers
    # -------------------------------------------------------------------------

    def _collect_timestamps(self, channels: Sequence[int], *, sort: bool = True) -> np.ndarray:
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

        timestamps = np.concatenate(chunks) if chunks else np.array([], dtype=np.uint64)
        if sort:
            timestamps = np.sort(timestamps)
        return timestamps

    def _compute_single_gate_width(
        self,
        timestamps: np.ndarray,
        *,
        gate_width_s: float,
        gate_width_timestamps: Optional[int],
        t_start_timestamp: int,
        t_stop_timestamp: int,
    ) -> tuple[float, float, float, float, int]:
        """
        Compute Y for one gate width.
        """
        timestamp_unit = float(self.data.timestamp_unit)

        if gate_width_timestamps is not None:
            n_total_timestamps = t_stop_timestamp - t_start_timestamp
            n_complete_gates = n_total_timestamps // gate_width_timestamps
            if n_complete_gates < 2:
                return np.nan, np.nan, np.nan, np.nan, int(n_complete_gates)

            stop_for_complete_gates = t_start_timestamp + n_complete_gates * gate_width_timestamps
            valid = (timestamps >= t_start_timestamp) & (timestamps < stop_for_complete_gates)
            ts = timestamps[valid]

            gate_indices = (ts - t_start_timestamp) // gate_width_timestamps
            counts = np.bincount(gate_indices.astype(np.int64), minlength=int(n_complete_gates))

        else:
            t_start_s = t_start_timestamp * timestamp_unit
            t_stop_s = t_stop_timestamp * timestamp_unit
            n_complete_gates = int(np.floor((t_stop_s - t_start_s) / gate_width_s))
            if n_complete_gates < 2:
                return np.nan, np.nan, np.nan, np.nan, int(n_complete_gates)

            t_stop_complete = t_start_s + n_complete_gates * gate_width_s
            time_s = timestamps.astype(np.float64) * timestamp_unit
            valid = (time_s >= t_start_s) & (time_s < t_stop_complete)
            gate_indices = np.floor((time_s[valid] - t_start_s) / gate_width_s).astype(np.int64)
            counts = np.bincount(gate_indices, minlength=int(n_complete_gates))

        y, mean, var, yerr = _feynman_y_from_counts(counts)
        return y, mean, var, yerr, int(n_complete_gates)

    def _require_curve(self) -> None:
        if self.gate_widths_s is None or self.y_values is None:
            raise RuntimeError("No Feynman curve has been computed yet")


# =============================================================================
# Models and numerical helpers
# =============================================================================

def _feynman_y_from_counts(counts: np.ndarray) -> tuple[float, float, float, float]:
    """
    Compute Y = Var/Mean - 1 from one count sequence.

    Returns
    -------
    Y, mean, variance, approximate_standard_error
    """
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.size

    if n < 2:
        return np.nan, np.nan, np.nan, np.nan

    mean = float(np.mean(counts))
    var = float(np.var(counts, ddof=1))

    if mean <= 0:
        return np.nan, mean, var, np.nan

    Y = var / mean - 1.0

    # First-order uncertainty propagation.
    # This is a diagnostic-level uncertainty, not a full covariance model.
    se_var = var * np.sqrt(2.0 / max(n - 1, 1))
    se_mean = np.sqrt(var / n) if var >= 0 else np.nan
    se_Y = np.sqrt((se_var / mean) ** 2 + ((var / mean**2) * se_mean) ** 2)

    return float(Y), mean, var, float(se_Y)


def one_region_feynman_model(T: np.ndarray, Yinf: float, alpha: float) -> np.ndarray:
    """
    One-region Feynman-alpha model:
        Y(T) = Yinf * [1 - (1 - exp(-alpha*T))/(alpha*T)]
    """
    T = np.asarray(T, dtype=np.float64)
    x = alpha * T
    out = np.empty_like(T)

    small = np.abs(x) < 1.0e-8
    # Expansion: 1 - (1-exp(-x))/x = x/2 - x^2/6 + ...
    out[small] = Yinf * (x[small] / 2.0)
    out[~small] = Yinf * (1.0 - (1.0 - np.exp(-x[~small])) / x[~small])
    return out


def _estimate_alpha_initial_from_feynman(T: np.ndarray, Y: np.ndarray, Yinf_guess: float) -> float:
    """
    Crude initial alpha estimate for the one-region Feynman model.

    The half-saturation point is roughly alpha*T ~ 1.6 for this model. This is
    used only as an optimizer starting point.
    """
    T = np.asarray(T, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    if not np.isfinite(Yinf_guess) or Yinf_guess <= 0:
        return 100.0

    target = 0.5 * Yinf_guess
    mask = np.isfinite(T) & np.isfinite(Y) & (Y > 0)
    if np.count_nonzero(mask) < 3:
        return 100.0

    Tm = T[mask]
    Ym = Y[mask]
    idx = int(np.argmin(np.abs(Ym - target)))
    T_half = float(Tm[idx])

    if T_half <= 0 or not np.isfinite(T_half):
        return 100.0

    return 1.6 / T_half
