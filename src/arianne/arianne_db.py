"""
arianne_db.py
=============
Build per-experiment enriched HDF5 files that combine logbook metadata
(detector type, region, position, gain, ...) with analysis results
(auto-Rossi and cross-Rossi histograms and fits).

HDF5 structure
--------------
/
  attrs: exp_id, date, detector_setup, mode, objective, start/end_time,
         cr1_cr2_height_mm, reactor_power_w, lin_vi_a, reactivity_pcm, notes
  channels/
    ch{N}/
      attrs: fc_type_id, fc_type, region, location, axial_position,
             cable, electronic_chain, gain, lld_mv, count_rate_logbook_cps
      auto_rossi/
        attrs: mode, bin_width_s, max_delay_s, trigger_count, ...
        histogram              [dataset, int64]
        delay_bin_centers_s    [dataset, float64]
        delay_bin_edges_s      [dataset, float64]
        normalized_per_trigger [dataset, float64]
        fit/
          attrs: model, alpha, alpha_uncertainty, A, B, success, fit_min_s, fit_max_s
          covariance           [dataset, float64]
      cross_rossi/
        assoc_ch{M}/           (ch{N} = trigger, ch{M} = associated)
          <same structure as auto_rossi/>

Usage — from notebook
---------------------
from arianne_db import build_experiment_hdf5

build_experiment_hdf5(
    exp_id="EXP15",
    auto_rossi_hdf5_dir=auto_rossi_hdf5_dir,
    cross_rossi_hdf5_dir=cross_rossi_hdf5_dir,
    logbook_yaml=Path("/path/to/data/logbook_metadata.yaml"),
    out_path=pwd / "EXP15_enriched.h5",
)

Usage — query
-------------
from arianne_db import query_channels

results = query_channels("EXP15_enriched.h5", region="Graphite")
for ch, info in results["channels"].items():
    print(ch, info["fc_type_id"], info.get("auto_alpha_s_inv"))
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml as _yaml
    _YAML_OK = True
except ImportError:
    _YAML_OK = False

try:
    import h5py as _h5
    _H5_OK = True
except ImportError:
    _H5_OK = False


# =============================================================================
# Public API
# =============================================================================

def build_experiment_hdf5(
    *,
    exp_id: str,
    auto_rossi_hdf5_dir: str | Path,
    cross_rossi_hdf5_dir: str | Path,
    logbook_yaml: str | Path,
    out_path: str | Path,
    overwrite: bool = True,
) -> Path:
    """
    Build an enriched HDF5 for one experiment.

    Parameters
    ----------
    exp_id:
        Experiment identifier, e.g. "EXP15".
    auto_rossi_hdf5_dir:
        Directory with files named  auto_ch{N}.h5
    cross_rossi_hdf5_dir:
        Directory with files named  cross_{T}_to_{A}.h5
    logbook_yaml:
        Path to logbook_metadata.yaml.
    out_path:
        Destination HDF5 path.
    overwrite:
        Overwrite if file already exists.

    Returns
    -------
    Path to the written file.
    """
    _require_deps()
    logbook = _load_yaml(logbook_yaml)
    meta, channels_meta = _resolve_metadata(logbook, exp_id)

    auto_dir  = Path(auto_rossi_hdf5_dir)
    cross_dir = Path(cross_rossi_hdf5_dir)
    out       = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with _h5.File(out, "w" if overwrite else "x") as hf:
        _write_exp_attrs(hf, exp_id, meta)
        ch_grp = hf.require_group("channels")

        for ch_id in sorted(channels_meta):
            ch = ch_grp.require_group(f"ch{ch_id}")

            # detector metadata attrs
            for k, v in channels_meta[ch_id].items():
                _attr(ch, k, v)

            # auto-Rossi
            auto_h5 = auto_dir / f"auto_ch{ch_id}.h5"
            if auto_h5.exists():
                _copy_rossi(auto_h5, ch.require_group("auto_rossi"))

            # cross-Rossi (this channel as trigger)
            cross_grp = ch.require_group("cross_rossi")
            for other_id in sorted(channels_meta):
                if other_id == ch_id:
                    continue
                cross_h5 = cross_dir / f"cross_{ch_id}_to_{other_id}.h5"
                if cross_h5.exists():
                    _copy_rossi(cross_h5, cross_grp.require_group(f"assoc_ch{other_id}"))

    print(f"[arianne_db] Enriched HDF5 saved: {out}")
    print(f"             Channels: {sorted(channels_meta)}")
    return out


def query_channels(
    hdf5_path: str | Path,
    *,
    region: str | None = None,
    fc_type: str | None = None,
) -> dict:
    """
    Load summary information from an enriched HDF5.

    Parameters
    ----------
    hdf5_path: path to an enriched HDF5 produced by build_experiment_hdf5.
    region: if given, keep only channels matching this region string
            ("Fuel", "Graphite", "Pb").
    fc_type: if given, keep only channels matching this fc_type
             ("CFUL", "CFUF", "HE3", "RS", ...).

    Returns
    -------
    dict with keys:
        "experiment" — experiment-level attrs dict
        "channels"   — dict keyed by channel int with detector info + fit results
    """
    _require_deps()
    results: dict[int, dict] = {}
    with _h5.File(hdf5_path, "r") as hf:
        exp_attrs = dict(hf.attrs)
        for ch_name, ch in hf.get("channels", {}).items():
            ch_id = int(ch_name.replace("ch", ""))
            ch_region  = str(ch.attrs.get("region", ""))
            ch_fc_type = str(ch.attrs.get("fc_type", ""))

            if region   and ch_region   != region:   continue
            if fc_type  and ch_fc_type  != fc_type:  continue

            entry = {k: _decode(v) for k, v in ch.attrs.items()}
            entry["channel"] = ch_id

            if "auto_rossi" in ch:
                ar = ch["auto_rossi"]
                fit_grp = ar.get("fit")
                if fit_grp is not None:
                    entry["auto_alpha_s_inv"]       = _decode(fit_grp.attrs.get("alpha",             np.nan))
                    entry["auto_alpha_uncertainty"]  = _decode(fit_grp.attrs.get("alpha_uncertainty", np.nan))
                    entry["auto_A"]                  = _decode(fit_grp.attrs.get("A",                 np.nan))
                    entry["auto_B"]                  = _decode(fit_grp.attrs.get("B",                 np.nan))

            results[ch_id] = entry

    return {"experiment": exp_attrs, "channels": results}


def summary_dataframe(hdf5_path: str | Path, **filter_kwargs) -> "pd.DataFrame":
    """
    Return a pandas DataFrame with one row per channel.
    Accepts the same filter arguments as query_channels().
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas required: pip install pandas") from exc

    res = query_channels(hdf5_path, **filter_kwargs)
    rows = list(res["channels"].values())
    df = pd.DataFrame(rows)
    if "channel" in df.columns:
        df = df.sort_values("channel").set_index("channel")
    return df


# =============================================================================
# Internal helpers
# =============================================================================

def _require_deps() -> None:
    if not _YAML_OK:
        raise ImportError("PyYAML required: pip install pyyaml")
    if not _H5_OK:
        raise ImportError("h5py required: pip install h5py")


def _load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return _yaml.safe_load(fh)


def _resolve_metadata(logbook: dict, exp_id: str) -> tuple[dict, dict[int, dict]]:
    exps = logbook.get("experiments", {})
    if exp_id not in exps:
        raise KeyError(f"Experiment '{exp_id}' not found in logbook")

    exp = dict(exps[exp_id])
    ds_id = exp.get("detector_setup")
    setups = logbook.get("detector_setups", {})

    channels: dict[int, dict] = {}
    if ds_id and ds_id in setups:
        for ch_id, ch_info in setups[ds_id].get("channels", {}).items():
            channels[int(ch_id)] = dict(ch_info)

    for ch_id, cps in (exp.get("channel_count_rates_cps") or {}).items():
        ch = int(ch_id)
        if ch not in channels:
            channels[ch] = {}
        if cps is not None:
            channels[ch]["count_rate_logbook_cps"] = float(cps)

    return exp, channels


def _write_exp_attrs(hf: "_h5.File", exp_id: str, meta: dict) -> None:
    meas = meta.get("measurement") or {}
    _attr(hf, "exp_id",              exp_id)
    _attr(hf, "date",                meta.get("date", ""))
    _attr(hf, "time",                meta.get("time", ""))
    _attr(hf, "detector_setup",      meta.get("detector_setup", ""))
    _attr(hf, "objective",           (meta.get("objective") or "").strip())
    _attr(hf, "mode",                meas.get("mode", ""))
    _attr(hf, "subcriticality",      meas.get("subcriticality", ""))
    _attr(hf, "reactivity_pcm",      meas.get("reactivity_pcm"))
    _attr(hf, "start_time",          meas.get("start_time"))
    _attr(hf, "end_time",            meas.get("end_time"))
    _attr(hf, "cr1_cr2_height_mm",   meas.get("cr1_cr2_height_mm"))
    _attr(hf, "reactor_power_w",     meas.get("reactor_power_w"))
    _attr(hf, "lin_vi_a",            meas.get("lin_vi_a"))
    _attr(hf, "notes",               (meta.get("notes") or "").strip())


def _copy_rossi(src_path: Path, dst: "_h5.Group") -> None:
    """Copy a rossi_alpha HDF5 (from save_results_hdf5) into dst group."""
    with _h5.File(src_path, "r") as src:
        for k, v in src.attrs.items():
            _attr(dst, k, v)
        for name, obj in src.items():
            if isinstance(obj, _h5.Dataset):
                if name in dst:
                    del dst[name]
                dst.create_dataset(name, data=obj[()])
            elif isinstance(obj, _h5.Group):
                sub = dst.require_group(name)
                for k, v in obj.attrs.items():
                    _attr(sub, k, v)
                # compute alpha_uncertainty from covariance (not stored by rossi_alpha)
                if "covariance" in obj and name == "fit":
                    cov = obj["covariance"][()]
                    if cov.ndim == 2 and cov.shape[0] >= 2:
                        _attr(sub, "alpha_uncertainty", float(np.sqrt(cov[1, 1])))
                for dname, dobj in obj.items():
                    if isinstance(dobj, _h5.Dataset):
                        if dname in sub:
                            del sub[dname]
                        sub.create_dataset(dname, data=dobj[()])


def _attr(grp: "_h5.Group", key: str, val: Any) -> None:
    if val is None:
        return
    try:
        if isinstance(val, (list, tuple)):
            if all(isinstance(v, (int, float)) for v in val):
                grp.attrs[key] = np.array(val, dtype=float)
            else:
                grp.attrs[key] = str(val)
        elif isinstance(val, str):
            grp.attrs[key] = val
        elif isinstance(val, (int, float, bool, np.integer, np.floating)):
            grp.attrs[key] = val
        else:
            grp.attrs[key] = str(val)
    except Exception:
        try:
            grp.attrs[key] = str(val)
        except Exception:
            pass


def _decode(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return val.item()
    return val
