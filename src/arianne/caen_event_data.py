"""
CAEN_event_data.py

Object-oriented raw-data layer for CAEN / CAEN R7771 pulse-train files.

Actions:
    - read .r77 binary files
    - represent events as an immutable-style CAENEventData object
    - preserve raw integer timestamps as the primary time quantity
    - write/read HDF5 caches
    - provide diagnostics, channel selection, duplicate checks, and explicit sorting

Terminology
-----------
timestamps
    Raw unsigned integer DAQ timestamps as stored in the binary file.

timestamp_unit
    Conversion factor from raw timestamp units to seconds. Default: 1e-8 s.

time_s
    Floating-point physical time in seconds, computed as:
        time_s = timestamps * timestamp_unit

record_extra
    The final 16-bit field in the binary record. Its interpretation is not
    assumed here. It is preserved for traceability.

Assumed .r77 binary formats
---------------------------
Full event-stream files:
    - 22-byte file header
    - repeated 12-byte event records
    - each record: uint64 timestamp, uint16 channel, uint16 record_extra
    - big-endian byte order
    - timestamp unit: 10 ns = 1e-8 s

    Equivalent struct format: '>QHH'

Single-channel files such as RawData_ch01.r77:
    - 22-byte file header
    - repeated 10-byte event records
    - each record: uint64 timestamp, uint16 record_extra
    - the channel is inferred from the filename or CAEN header marker

    Equivalent struct format: '>QH'

HDF5 layout
-----------
/
├── attrs
│   ├── format = "CAEN_EVENT_DATA"
│   ├── version = "0.1"
│   ├── timestamp_unit_s = 1e-8
│   ├── source_format = "r77", "r77_collection", or "hdf5"
│   ├── source_file = "..."
│   ├── header_size_bytes = 22
│   ├── record_size_bytes = 12
│   └── byte_order = "big-endian"
│
├── events/
│   ├── timestamps      uint64, shape (N,)
│   ├── channels        uint16, shape (N,)
│   └── record_extra    uint16, shape (N,) optional
│
└── channels/                       optional convenience copy
    ├── 3/
    │   ├── attrs                   optional logbook detector metadata
    │   ├── timestamps
    │   └── record_extra
    ├── 9/
    │   ├── attrs
    │   ├── timestamps
    │   └── record_extra
    └── ...

Important design choice
-----------------------
Events are NOT sorted automatically. The original DAQ/file order is preserved.
Use is_time_ordered() to check ordering and sort_by_timestamp() to explicitly
create a sorted copy.
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


R77_TIMESTAMP_UNIT_DEFAULT = 1.0e-8
R77_HEADER_SIZE_DEFAULT = 22
R77_RECORD_SIZE_DEFAULT = 12
R77_SINGLE_CHANNEL_RECORD_SIZE = 10
R77_BYTE_ORDER = "big-endian"
R77_RECORD_FORMAT_FULL = "full"
R77_RECORD_FORMAT_SINGLE_CHANNEL = "single_channel"
HDF5_FORMAT_NAME = "CAEN_EVENT_DATA"
HDF5_FORMAT_VERSION = "0.1"


def _require_h5py() -> None:
    if h5py is None:
        raise ImportError(
            "h5py is required for HDF5 support. Install it with: pip install h5py"
        )


def r77_event_dtype() -> np.dtype:
    """
    Return the assumed NumPy dtype for one .r77 event record.

    The dtype is big-endian and maps to struct format '>QHH'.
    """
    return np.dtype([
        ("timestamp", ">u8"),
        ("channel", ">u2"),
        ("record_extra", ">u2"),
    ])


def r77_single_channel_event_dtype() -> np.dtype:
    """
    Return the assumed NumPy dtype for one single-channel .r77 event record.

    The dtype is big-endian and maps to struct format '>QH'. The channel label
    is not stored in each record; it must be inferred separately.
    """
    return np.dtype([
        ("timestamp", ">u8"),
        ("record_extra", ">u2"),
    ])


def check_r77_file_size(filename: str | Path, *, header_size: int = R77_HEADER_SIZE_DEFAULT, 
                        record_size: int = R77_RECORD_SIZE_DEFAULT,
                        ) -> dict[str, Any]:
    """
    Check whether a .r77 file has size compatible with:
        header_size + N * record_size
    """
    path = Path(filename)
    nbytes = path.stat().st_size
    payload = nbytes - header_size

    valid = payload >= 0 and payload % record_size == 0
    n_records = payload // record_size if payload >= 0 else 0
    remainder = payload % record_size if payload >= 0 else None

    return {
        "filename": str(path),
        "file_size_bytes": int(nbytes),
        "header_size_bytes": int(header_size),
        "record_size_bytes": int(record_size),
        "payload_bytes": int(payload),
        "valid_record_alignment": bool(valid),
        "n_records": int(n_records),
        "remainder_bytes": None if remainder is None else int(remainder),
    }


@dataclass(frozen=True)
class _R77InputFile:
    path: Path
    record_format: str
    channel: Optional[int]
    size_report: dict[str, Any]
    n_records: int
    record_size: int


def _normalize_input_r77(input_r77: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(input_r77, (str, Path)):
        paths = [Path(input_r77)]
    elif isinstance(input_r77, SequenceABC):
        paths = [Path(path) for path in input_r77]
    else:
        raise TypeError("input_r77 must be a path or a sequence of paths")

    if not paths:
        raise ValueError("input_r77 must contain at least one file")

    return paths


def _infer_single_channel_from_filename(path: Path) -> Optional[int]:
    match = re.search(
        r"(?:^|[_-])ch(?:annel)?0*([0-9]+)(?=$|[_-])",
        path.stem,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return int(match.group(1))


def _infer_single_channel_from_header(path: Path, *, header_size: int) -> Optional[int]:
    if header_size <= 14:
        return None

    with open(path, "rb") as f:
        header = f.read(header_size)

    if len(header) > 14 and header[13] == 1:
        return int(header[14])

    return None


def _infer_single_channel(
    path: Path,
    *,
    header_size: int,
    channel_override: Optional[int] = None,
) -> Optional[int]:
    filename_channel = _infer_single_channel_from_filename(path)
    header_channel = _infer_single_channel_from_header(path, header_size=header_size)

    inferred = filename_channel if filename_channel is not None else header_channel
    if channel_override is not None:
        override = int(channel_override)
        if inferred is not None and inferred != override:
            raise ValueError(
                f"Single-channel label mismatch for {path}: inferred {inferred}, "
                f"override {override}"
            )
        inferred = override

    if (
        filename_channel is not None
        and header_channel is not None
        and filename_channel != header_channel
    ):
        raise ValueError(
            f"Single-channel label mismatch for {path}: filename gives "
            f"{filename_channel}, header gives {header_channel}"
        )

    return inferred


def _inspect_r77_input_file(
    filename: str | Path,
    *,
    header_size: int,
    validate_size: bool = True,
    single_channel: Optional[int] = None,
) -> _R77InputFile:
    path = Path(filename)

    full_report = check_r77_file_size(
        path,
        header_size=header_size,
        record_size=R77_RECORD_SIZE_DEFAULT,
    )
    single_report = check_r77_file_size(
        path,
        header_size=header_size,
        record_size=R77_SINGLE_CHANNEL_RECORD_SIZE,
    )

    inferred_channel = _infer_single_channel(
        path,
        header_size=header_size,
        channel_override=single_channel,
    )

    full_valid = bool(full_report["valid_record_alignment"])
    single_valid = bool(single_report["valid_record_alignment"])

    if single_channel is not None and not single_valid:
        raise ValueError(f"Invalid single-channel .r77 file alignment: {single_report}")

    use_single_channel = False
    if single_channel is not None:
        use_single_channel = True
    elif single_valid and inferred_channel is not None:
        use_single_channel = not _full_records_look_like_one_channel(
            path,
            header_size=header_size,
            channel=int(inferred_channel),
        )
    elif single_valid and not full_valid:
        raise ValueError(
            f"{path} looks like a 10-byte single-channel .r77 file, but the "
            "channel label could not be inferred from the filename or header"
        )
    elif not full_valid:
        if validate_size:
            raise ValueError(
                "Invalid .r77 file alignment for both known formats: "
                f"full={full_report}, single_channel={single_report}"
            )

    if use_single_channel:
        return _R77InputFile(
            path=path,
            record_format=R77_RECORD_FORMAT_SINGLE_CHANNEL,
            channel=int(inferred_channel),
            size_report=single_report,
            n_records=int(single_report["n_records"]),
            record_size=R77_SINGLE_CHANNEL_RECORD_SIZE,
        )

    return _R77InputFile(
        path=path,
        record_format=R77_RECORD_FORMAT_FULL,
        channel=None,
        size_report=full_report,
        n_records=int(full_report["n_records"]),
        record_size=R77_RECORD_SIZE_DEFAULT,
    )


def _full_records_look_like_one_channel(
    path: Path,
    *,
    header_size: int,
    channel: int,
    sample_records: int = 4096,
) -> bool:
    full_report = check_r77_file_size(
        path,
        header_size=header_size,
        record_size=R77_RECORD_SIZE_DEFAULT,
    )
    if not full_report["valid_record_alignment"] or full_report["n_records"] == 0:
        return False

    raw = np.fromfile(
        path,
        dtype=r77_event_dtype(),
        count=min(sample_records, int(full_report["n_records"])),
        offset=header_size,
    )
    if raw.size == 0:
        return False

    expected_channels = [int(channel)]
    if channel > 0:
        expected_channels.append(int(channel) - 1)

    return bool(np.all(np.isin(raw["channel"], expected_channels)))


def _r77_dtype_for_input(info: _R77InputFile) -> np.dtype:
    if info.record_format == R77_RECORD_FORMAT_SINGLE_CHANNEL:
        return r77_single_channel_event_dtype()
    return r77_event_dtype()


def _iter_r77_record_chunks(
    info: _R77InputFile,
    *,
    header_size: int,
    chunk_events: int,
) -> Any:
    dtype = _r77_dtype_for_input(info)

    with open(info.path, "rb") as f:
        f.seek(header_size)

        processed = 0
        while processed < info.n_records:
            n = min(chunk_events, info.n_records - processed)
            raw = np.fromfile(f, dtype=dtype, count=n)
            if raw.size == 0:
                break

            yield raw
            processed += raw.size


@dataclass(frozen=True)
class CAENEventData:
    """
    Immutable-style container for CAEN event data.

    Parameters
    ----------
    timestamps:
        Raw integer DAQ timestamps. These are the primary time coordinates.
    channels:
        Original DAQ channel labels.
    record_extra:
        Optional third uint16 field from each binary record.
    power:
        Optional power level in mW, if known from external information.
    timestamp_unit:
        Seconds per timestamp unit. Default 1e-8 s.
    metadata:
        Free metadata dictionary. The object stores a shallow copy.
    """

    timestamps: np.ndarray
    channels: np.ndarray
    power: Optional[float] = None
    record_extra: Optional[np.ndarray] = None
    timestamp_unit: float = R77_TIMESTAMP_UNIT_DEFAULT
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps, dtype=np.uint64)
        channels = np.asarray(self.channels, dtype=np.uint16)

        if timestamps.ndim != 1:
            raise ValueError("timestamps must be a one-dimensional array")
        if channels.ndim != 1:
            raise ValueError("channels must be a one-dimensional array")
        if timestamps.shape[0] != channels.shape[0]:
            raise ValueError("timestamps and channels must have the same length")

        if self.record_extra is not None:
            record_extra = np.asarray(self.record_extra, dtype=np.uint16)
            if record_extra.ndim != 1:
                raise ValueError("record_extra must be a one-dimensional array")
            if record_extra.shape[0] != timestamps.shape[0]:
                raise ValueError("record_extra must have the same length as timestamps")
        else:
            record_extra = None

        if self.timestamp_unit <= 0:
            raise ValueError("timestamp_unit must be positive")

        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "record_extra", record_extra)
        object.__setattr__(self, "timestamp_unit", float(self.timestamp_unit))
        object.__setattr__(self, "metadata", dict(self.metadata))

    # -------------------------------------------------------------------------
    # Constructors
    # -------------------------------------------------------------------------

    @classmethod
    def from_r77(cls, filename: str | Path, *, timestamp_unit: float = R77_TIMESTAMP_UNIT_DEFAULT, 
                    header_size: int = R77_HEADER_SIZE_DEFAULT, validate_size: bool = True, 
                    metadata: Optional[dict[str, Any]] = None,
                    single_channel: Optional[int] = None) -> "CAENEventData":
        """
        Read a CAEN/CAEN .r77 file.

        Events are preserved in the order in which they appear in the file.
        No sorting is applied.
        """
        path = Path(filename)

        input_info = _inspect_r77_input_file(
            path,
            header_size=header_size,
            validate_size=validate_size,
            single_channel=single_channel,
        )

        raw = np.fromfile(
            path,
            dtype=_r77_dtype_for_input(input_info),
            offset=header_size,
        )

        if input_info.record_format == R77_RECORD_FORMAT_SINGLE_CHANNEL:
            channels = np.full(raw.size, int(input_info.channel), dtype=np.uint16)
        else:
            channels = raw["channel"]

        meta = dict(metadata or {})
        meta.update({
            "source_format": "r77",
            "source_file": str(path),
            "header_size_bytes": int(header_size),
            "record_size_bytes": int(input_info.record_size),
            "record_format": input_info.record_format,
            "byte_order": R77_BYTE_ORDER,
            "file_size_report": input_info.size_report,
        })
        if input_info.channel is not None:
            meta["single_channel"] = int(input_info.channel)

        return cls(
            timestamps=raw["timestamp"],
            channels=channels,
            record_extra=raw["record_extra"],
            timestamp_unit=timestamp_unit,
            metadata=meta,
        )

    @classmethod
    def convert_r77_to_hdf5_chunked(cls, input_r77: str | Path | Sequence[str | Path], output_h5: str | Path, *, 
                                    timestamp_unit: float = R77_TIMESTAMP_UNIT_DEFAULT, 
                                    header_size: int = R77_HEADER_SIZE_DEFAULT, save_events: bool = False, 
                                    save_channels: bool = True, save_record_extra: bool = False, 
                                    nominal_power: Optional[float] = None, nominal_power_unit: str = "W", 
                                    chunk_events: int = 5_000_000, compression: Optional[str] = None, 
                                    compression_opts: Optional[int] = None, shuffle: bool = True, 
                                    overwrite: bool = True,
                                    logbook_yaml: Optional[str | Path] = None,
                                    exp_id: Optional[str] = None,
                                    ) -> dict[str, Any]:
        """
        Convert one or more .r77 files directly to HDF5 without loading them
        fully in RAM.

        This is intended for large files, e.g. tens of GB.

        Parameters
        ----------
        input_r77:
            Input CAEN .r77 binary file, or a sequence of files. A sequence can
            contain single-channel files such as RawData_ch01.r77,
            RawData_ch02.r77, ...
        output_h5:
            Output HDF5 file.
        save_events:
            If True, write the global event stream under /events.
        save_channels:
            If True, write channel-separated streams under /channels/<channel>.
        save_record_extra:
            If True, preserve the third uint16 field.
        nominal_power:
            Optional nominal reactor/source power saved as a root HDF5 attribute.
        nominal_power_unit:
            Unit of nominal_power, e.g. "W", "kW", "MW".
        chunk_events:
            Number of event records read per chunk.
        compression:
            HDF5 compression. For large first-pass conversion, None is fastest.
        compression_opts:
            Compression level/options if compression is used.
        shuffle:
            HDF5 shuffle filter.
        overwrite:
            If True, overwrite existing output file.
        logbook_yaml:
            Optional path to logbook_metadata.yaml. If provided, experiment
            metadata is written as root attributes and detector metadata is
            written as attributes under /channels/<channel>.
        exp_id:
            Experiment identifier, e.g. "EXP02". If omitted and logbook_yaml
            is provided, it is inferred from the output_h5 parent folder name.

        Notes
        -----
        If save_channels=True, the method performs a first pass to count events per
        channel and a second pass to write datasets of known final size.

        If save_events=True, /events is written during the second pass as well.
        For multiple input files, /events is written in input-file order.
        """
        _require_h5py()

        if not save_events and not save_channels:
            raise ValueError("At least one of save_events or save_channels must be True")

        input_paths = _normalize_input_r77(input_r77)
        output_path = Path(output_h5)
        mode = "w" if overwrite else "x"

        if chunk_events <= 0:
            raise ValueError("chunk_events must be positive")

        input_infos = [
            _inspect_r77_input_file(path, header_size=header_size)
            for path in input_paths
        ]
        source_files = [str(info.path) for info in input_infos]
        record_sizes = sorted({int(info.record_size) for info in input_infos})
        record_formats = [info.record_format for info in input_infos]
        n_events = int(sum(info.n_records for info in input_infos))

        # ------------------------------------------------------------------
        # Pass 1: count events per channel if needed.
        # ------------------------------------------------------------------
        channel_counts: dict[int, int] = {}

        if save_channels:
            for info in input_infos:
                if info.record_format == R77_RECORD_FORMAT_SINGLE_CHANNEL:
                    ch = int(info.channel)
                    channel_counts[ch] = channel_counts.get(ch, 0) + int(info.n_records)
                    continue

                for raw in _iter_r77_record_chunks(
                    info,
                    header_size=header_size,
                    chunk_events=chunk_events,
                ):
                    values, counts = np.unique(raw["channel"], return_counts=True)
                    for ch, count in zip(values, counts):
                        channel_counts[int(ch)] = channel_counts.get(int(ch), 0) + int(count)

        # ------------------------------------------------------------------
        # Create HDF5 datasets.
        # ------------------------------------------------------------------
        logbook = None
        if logbook_yaml is not None:
            logbook = _load_logbook_metadata(logbook_yaml)

        logbook_metadata_summary = None

        with h5py.File(output_path, mode) as h5:
            h5.attrs["format"] = HDF5_FORMAT_NAME
            h5.attrs["version"] = HDF5_FORMAT_VERSION
            h5.attrs["timestamp_unit_s"] = float(timestamp_unit)
            h5.attrs["n_events"] = int(n_events)

            h5.attrs["source_format"] = "r77" if len(input_infos) == 1 else "r77_collection"
            h5.attrs["source_file"] = source_files[0] if len(source_files) == 1 else "\n".join(source_files)
            h5.attrs["source_n_files"] = int(len(input_infos))
            h5.attrs["header_size_bytes"] = int(header_size)
            h5.attrs["record_size_bytes"] = int(record_sizes[0]) if len(record_sizes) == 1 else -1
            h5.attrs["byte_order"] = R77_BYTE_ORDER
            h5.attrs["events_order"] = "source_file_order"
            _write_hdf5_attr(h5.attrs, "source_files", source_files)
            _write_hdf5_attr(h5.attrs, "record_sizes_bytes", record_sizes)
            _write_hdf5_attr(h5.attrs, "record_formats", record_formats)

            h5.attrs["contains_events_group"] = bool(save_events)
            h5.attrs["contains_channels_group"] = bool(save_channels)
            h5.attrs["contains_record_extra"] = bool(save_record_extra)

            if nominal_power is not None:
                h5.attrs["nominal_power"] = float(nominal_power)
                h5.attrs["nominal_power_unit"] = str(nominal_power_unit)

            if len(input_infos) == 1:
                report_group = h5.create_group("file_size_report")
                _write_r77_input_report(report_group, input_infos[0])
            else:
                reports_group = h5.create_group("file_size_reports")
                for i, info in enumerate(input_infos):
                    report_group = reports_group.create_group(str(i))
                    report_group.attrs["input_index"] = int(i)
                    _write_r77_input_report(report_group, info)

            events_group = None
            d_events_timestamps = None
            d_events_channels = None
            d_events_extra = None

            if save_events:
                events_group = h5.create_group("events")

                d_events_timestamps = _create_resizable_or_fixed_dataset(
                    events_group,
                    "timestamps",
                    shape=(n_events,),
                    dtype=np.uint64,
                    chunk_events=chunk_events,
                    compression=compression,
                    compression_opts=compression_opts,
                    shuffle=shuffle,
                )

                d_events_channels = _create_resizable_or_fixed_dataset(
                    events_group,
                    "channels",
                    shape=(n_events,),
                    dtype=np.uint16,
                    chunk_events=chunk_events,
                    compression=compression,
                    compression_opts=compression_opts,
                    shuffle=shuffle,
                )

                if save_record_extra:
                    d_events_extra = _create_resizable_or_fixed_dataset(
                        events_group,
                        "record_extra",
                        shape=(n_events,),
                        dtype=np.uint16,
                        chunk_events=chunk_events,
                        compression=compression,
                        compression_opts=compression_opts,
                        shuffle=shuffle,
                    )

            channel_group = None
            channel_datasets: dict[int, dict[str, Any]] = {}
            channel_offsets: dict[int, int] = {}

            if save_channels:
                channel_group = h5.create_group("channels")

                for ch in sorted(channel_counts):
                    count = channel_counts[ch]
                    group = channel_group.create_group(str(ch))
                    group.attrs["channel"] = int(ch)
                    group.attrs["n_events"] = int(count)

                    d_timestamps = _create_resizable_or_fixed_dataset(
                        group,
                        "timestamps",
                        shape=(count,),
                        dtype=np.uint64,
                        chunk_events=min(chunk_events, max(count, 1)),
                        compression=compression,
                        compression_opts=compression_opts,
                        shuffle=shuffle,
                    )

                    d_extra = None
                    if save_record_extra:
                        d_extra = _create_resizable_or_fixed_dataset(
                            group,
                            "record_extra",
                            shape=(count,),
                            dtype=np.uint16,
                            chunk_events=min(chunk_events, max(count, 1)),
                            compression=compression,
                            compression_opts=compression_opts,
                            shuffle=shuffle,
                        )

                    channel_datasets[ch] = {
                        "timestamps": d_timestamps,
                        "record_extra": d_extra,
                    }
                    channel_offsets[ch] = 0

            # ------------------------------------------------------------------
            # Pass 2: write data.
            # ------------------------------------------------------------------
            global_offset = 0
            for info in input_infos:
                for raw in _iter_r77_record_chunks(
                    info,
                    header_size=header_size,
                    chunk_events=chunk_events,
                ):
                    timestamps = raw["timestamp"].astype(np.uint64, copy=False)
                    if info.record_format == R77_RECORD_FORMAT_SINGLE_CHANNEL:
                        channels = None
                        if save_events:
                            channels = np.full(raw.size, int(info.channel), dtype=np.uint16)
                    else:
                        channels = raw["channel"].astype(np.uint16, copy=False)

                    if save_events:
                        i0 = global_offset
                        i1 = global_offset + raw.size
                        d_events_timestamps[i0:i1] = timestamps
                        d_events_channels[i0:i1] = channels
                        if save_record_extra:
                            d_events_extra[i0:i1] = raw["record_extra"].astype(np.uint16, copy=False)
                        global_offset = i1

                    if save_channels:
                        if info.record_format == R77_RECORD_FORMAT_SINGLE_CHANNEL:
                            ch = int(info.channel)
                            j0 = channel_offsets[ch]
                            j1 = j0 + raw.size

                            channel_datasets[ch]["timestamps"][j0:j1] = timestamps

                            if save_record_extra:
                                channel_datasets[ch]["record_extra"][j0:j1] = raw["record_extra"].astype(
                                    np.uint16,
                                    copy=False,
                                )

                            channel_offsets[ch] = j1
                        else:
                            unique_channels = np.unique(channels)
                            for ch_np in unique_channels:
                                ch = int(ch_np)
                                mask = channels == ch_np
                                m = int(np.count_nonzero(mask))

                                j0 = channel_offsets[ch]
                                j1 = j0 + m

                                channel_datasets[ch]["timestamps"][j0:j1] = timestamps[mask]

                                if save_record_extra:
                                    channel_datasets[ch]["record_extra"][j0:j1] = raw["record_extra"][mask].astype(
                                        np.uint16,
                                        copy=False,
                                    )

                                channel_offsets[ch] = j1

            # Check channel offsets.
            if save_channels:
                for ch, expected in channel_counts.items():
                    written = channel_offsets[ch]
                    if written != expected:
                        raise RuntimeError(
                            f"Channel {ch}: wrote {written} events, expected {expected}"
                        )

            if logbook is not None:
                logbook_metadata_summary = _write_logbook_metadata_to_open_hdf5(
                    h5,
                    logbook=logbook,
                    exp_id=_infer_exp_id(exp_id, output_path),
                    logbook_yaml=logbook_yaml,
                    overwrite_existing=True,
                    remove_nominal_power=nominal_power is None,
                )

        return {
            "input_r77": source_files[0] if len(source_files) == 1 else source_files,
            "input_files": source_files,
            "output_h5": str(output_path),
            "n_events": int(n_events),
            "save_events": bool(save_events),
            "save_channels": bool(save_channels),
            "save_record_extra": bool(save_record_extra),
            "channel_counts": channel_counts,
            "record_formats": record_formats,
            "record_sizes_bytes": record_sizes,
            "nominal_power": nominal_power,
            "nominal_power_unit": nominal_power_unit if nominal_power is not None else None,
            "logbook_metadata": logbook_metadata_summary,
        }

    @classmethod
    def from_hdf5(
        cls,
        filename: str | Path,
        *,
        channels: Optional[Sequence[int]] = None,
        read_record_extra: bool = True,
        prefer_channels_group: bool = True,
        sort_combined_channels: bool = True,
    ) -> "CAENEventData":
        """
        Read a CAENEventData object from an HDF5 cache.

        Supported layouts
        -----------------
        1. /events only:
            /events/timestamps
            /events/channels
            /events/record_extra optional

        2. /channels only:
            /channels/<ch>/timestamps
            /channels/<ch>/record_extra optional

        3. both /events and /channels.

        Parameters
        ----------
        filename:
            HDF5 file to read.

        channels:
            Optional list of channels to read. If None, read all available channels.

        read_record_extra:
            If True, read record_extra if present. If False, ignore it.

        prefer_channels_group:
            If True and channels are requested, read directly from /channels/<ch>
            when available. This is faster for large files.

            If False, read from /events and then filter. This preserves the global
            event order, but requires reading the full /events dataset.

        sort_combined_channels:
            Relevant when reading from /channels, especially with multiple channels.
            If True, the returned object is sorted by timestamp, because /channels
            does not preserve the original global inter-channel event order.

            If False, channels are concatenated in the order requested.

        Returns
        -------
        CAENEventData
            Object containing selected events.
        """
        _require_h5py()

        path = Path(filename)

        with h5py.File(path, "r") as h5:
            fmt = h5.attrs.get("format", None)
            if isinstance(fmt, bytes):
                fmt = fmt.decode()

            if fmt != HDF5_FORMAT_NAME:
                raise ValueError(
                    f"Unsupported HDF5 format {fmt!r}; expected {HDF5_FORMAT_NAME!r}"
                )

            timestamp_unit = float(
                h5.attrs.get("timestamp_unit_s", R77_TIMESTAMP_UNIT_DEFAULT)
            )

            metadata = {
                key: _hdf5_attr_to_python(value)
                for key, value in h5.attrs.items()
            }
            metadata["source_format"] = "hdf5"
            metadata["source_file"] = str(path)

            has_events = "events" in h5
            has_channels = "channels" in h5

            if not has_events and not has_channels:
                raise ValueError(
                    "Invalid HDF5 cache: file contains neither /events nor /channels"
                )

            # ------------------------------------------------------------
            # Case A: read from /channels.
            # This is preferred for large files when specific channels are requested.
            # It also handles channels-only HDF5 files.
            # ------------------------------------------------------------
            should_read_from_channels = (
                has_channels
                and (
                    not has_events
                    or channels is not None and prefer_channels_group
                )
            )

            if should_read_from_channels:
                available_channel_keys = sorted(
                    h5["channels"].keys(),
                    key=lambda x: int(x),
                )

                if channels is None:
                    selected_channels = [int(k) for k in available_channel_keys]
                else:
                    selected_channels = [int(ch) for ch in channels]

                timestamps_list: list[np.ndarray] = []
                channels_list: list[np.ndarray] = []
                extra_list: list[np.ndarray] = []
                extra_available_for_all = True

                for ch in selected_channels:
                    key = str(int(ch))

                    if key not in h5["channels"]:
                        # Missing requested channels are skipped.
                        # If you prefer strict behavior, replace this with raise KeyError.
                        continue

                    group = h5["channels"][key]

                    if "timestamps" not in group:
                        raise ValueError(f"Missing dataset /channels/{key}/timestamps")

                    ts = group["timestamps"][:]
                    timestamps_list.append(ts.astype(np.uint64, copy=False))
                    channels_list.append(
                        np.full(ts.shape, int(ch), dtype=np.uint16)
                    )

                    if read_record_extra:
                        if "record_extra" in group:
                            extra_list.append(
                                group["record_extra"][:].astype(np.uint16, copy=False)
                            )
                        else:
                            extra_available_for_all = False

                if not timestamps_list:
                    return cls(
                        timestamps=np.array([], dtype=np.uint64),
                        channels=np.array([], dtype=np.uint16),
                        record_extra=None,
                        timestamp_unit=timestamp_unit,
                        metadata=metadata,
                    )

                timestamps_arr = np.concatenate(timestamps_list)
                channels_arr = np.concatenate(channels_list)

                record_extra_arr = None
                if read_record_extra and extra_list and extra_available_for_all:
                    record_extra_arr = np.concatenate(extra_list)
                elif read_record_extra and extra_list and not extra_available_for_all:
                    # Partial record_extra is dangerous: better to ignore it than
                    # return misaligned arrays.
                    record_extra_arr = None

                if sort_combined_channels and timestamps_arr.size > 1:
                    order = np.argsort(timestamps_arr, kind="mergesort")
                    timestamps_arr = timestamps_arr[order]
                    channels_arr = channels_arr[order]
                    if record_extra_arr is not None:
                        record_extra_arr = record_extra_arr[order]

                metadata["read_from"] = "channels"
                metadata["selected_channels"] = selected_channels
                metadata["sort_combined_channels"] = bool(sort_combined_channels)

                return cls(
                    timestamps=timestamps_arr,
                    channels=channels_arr,
                    record_extra=record_extra_arr,
                    timestamp_unit=timestamp_unit,
                    metadata=metadata,
                )

            # ------------------------------------------------------------
            # Case B: read from /events.
            # This preserves the current /events order.
            # ------------------------------------------------------------
            if has_events:
                events = h5["events"]

                if "timestamps" not in events:
                    raise ValueError("Missing dataset /events/timestamps")
                if "channels" not in events:
                    raise ValueError("Missing dataset /events/channels")

                timestamps_arr = events["timestamps"][:].astype(np.uint64, copy=False)
                channels_arr = events["channels"][:].astype(np.uint16, copy=False)

                record_extra_arr = None
                if read_record_extra and "record_extra" in events:
                    record_extra_arr = events["record_extra"][:].astype(
                        np.uint16,
                        copy=False,
                    )

                metadata["read_from"] = "events"

                data = cls(
                    timestamps=timestamps_arr,
                    channels=channels_arr,
                    record_extra=record_extra_arr,
                    timestamp_unit=timestamp_unit,
                    metadata=metadata,
                )

                if channels is not None:
                    data = data.select_channels(channels)

                return data

            # This should only be reached if something inconsistent happened.
            raise RuntimeError("Could not read HDF5 file with available layout")

    @classmethod
    def add_logbook_metadata_to_hdf5(
        cls,
        hdf5_path: str | Path,
        logbook_yaml: str | Path,
        *,
        exp_id: Optional[str] = None,
        overwrite_existing: bool = True,
    ) -> dict[str, Any]:
        """
        Add logbook metadata to an existing RawData.h5-style file.

        Experiment-level metadata from logbook_metadata.yaml is written as root
        attributes. Detector metadata is written to existing channel groups under
        /channels/<channel>.

        If overwrite_existing is False, existing HDF5 attributes are left
        unchanged and only missing metadata attributes are added.
        """
        _require_h5py()

        path = Path(hdf5_path)
        logbook = _load_logbook_metadata(logbook_yaml)

        with h5py.File(path, "r+") as h5:
            return _write_logbook_metadata_to_open_hdf5(
                h5,
                logbook=logbook,
                exp_id=_infer_exp_id(exp_id, path),
                logbook_yaml=logbook_yaml,
                overwrite_existing=overwrite_existing,
                remove_nominal_power=overwrite_existing,
            )

    @classmethod
    def add_logbook_metadata_to_rawdata_files(
        cls,
        experiment_dirs: str | Path | Sequence[str | Path],
        logbook_yaml: str | Path,
        *,
        data_root: Optional[str | Path] = None,
        filename: str = "RawData.h5",
        overwrite_existing: bool = True,
        missing: str = "skip",
    ) -> dict[str, Any]:
        """
        Add logbook metadata to RawData.h5 files inside a list of experiment folders.

        experiment_dirs can contain paths such as data/EXP02 or identifiers such as
        EXP02. If an identifier is passed, data_root is used when provided; otherwise
        ./data/<EXP_ID> is tried as a convenience.

        If overwrite_existing is False, existing HDF5 attributes are left
        unchanged and only missing metadata attributes are added.
        """
        _require_h5py()

        if missing not in {"skip", "raise"}:
            raise ValueError("missing must be 'skip' or 'raise'")

        if isinstance(experiment_dirs, (str, Path)):
            entries = [experiment_dirs]
        elif isinstance(experiment_dirs, SequenceABC):
            entries = list(experiment_dirs)
        else:
            raise TypeError("experiment_dirs must be a path or a sequence of paths")

        if not entries:
            raise ValueError("experiment_dirs must contain at least one folder")

        logbook = _load_logbook_metadata(logbook_yaml)
        updated: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for entry in entries:
            exp_dir = _resolve_experiment_dir(entry, data_root=data_root)
            hdf5_path = exp_dir / filename

            if not hdf5_path.exists():
                item = {
                    "experiment_dir": str(exp_dir),
                    "hdf5_path": str(hdf5_path),
                    "reason": "missing_hdf5",
                }
                if missing == "raise":
                    raise FileNotFoundError(f"Missing HDF5 file: {hdf5_path}")
                skipped.append(item)
                continue

            exp_id = exp_dir.name
            with h5py.File(hdf5_path, "r+") as h5:
                result = _write_logbook_metadata_to_open_hdf5(
                    h5,
                    logbook=logbook,
                    exp_id=exp_id,
                    logbook_yaml=logbook_yaml,
                    overwrite_existing=overwrite_existing,
                    remove_nominal_power=overwrite_existing,
                )
            result["hdf5_path"] = str(hdf5_path)
            updated.append(result)

        return {
            "updated": updated,
            "skipped": skipped,
        }

    # -------------------------------------------------------------------------
    # HDF5 writer
    # -------------------------------------------------------------------------

    def to_hdf5(
        self,
        filename: str | Path,
        *,
        save_events: bool = True,
        save_channels: bool = False,
        save_record_extra: bool = False,
        nominal_power: Optional[float] = None,
        nominal_power_unit: str = "mW",
        compression: Optional[str] = "gzip",
        compression_opts: Optional[int] = 4,
        shuffle: bool = True,
        overwrite: bool = True,
        logbook_yaml: Optional[str | Path] = None,
        exp_id: Optional[str] = None,
    ) -> None:
        """
        Write this object to an HDF5 cache.

        Parameters
        ----------
        save_events:
            If True, write the global event stream under /events/.
            This preserves the current object order.

        save_channels:
            If True, write channel-separated event streams under /channels/<channel>/.
            These are convenience copies for fast per-channel access.

        save_record_extra:
            If True and self.record_extra is available, write record_extra datasets.
            If False, only timestamps/channels are written.

        compression, compression_opts, shuffle:
            HDF5 compression options.

        overwrite:
            If True, overwrite an existing file. If False, fail if the file exists.

        logbook_yaml:
            Optional path to logbook_metadata.yaml. If provided, experiment
            metadata is written as root attributes and detector metadata is
            written as attributes under /channels/<channel>.

        exp_id:
            Experiment identifier, e.g. "EXP02". If omitted and logbook_yaml
            is provided, it is inferred from the output file parent folder name.

        Notes
        -----
        At least one of save_events or save_channels must be True.

        The object is not sorted before writing. The current order is preserved in
        /events. The /channels datasets preserve the relative order inherited from
        the current object.
        """
        _require_h5py()

        if not save_events and not save_channels:
            raise ValueError("At least one of save_events or save_channels must be True")

        path = Path(filename)
        mode = "w" if overwrite else "x"

        write_extra = bool(save_record_extra and self.record_extra is not None)
        logbook = None
        if logbook_yaml is not None:
            logbook = _load_logbook_metadata(logbook_yaml)

        with h5py.File(path, mode) as h5:
            h5.attrs["format"] = HDF5_FORMAT_NAME
            h5.attrs["version"] = HDF5_FORMAT_VERSION
            h5.attrs["timestamp_unit_s"] = float(self.timestamp_unit)
            h5.attrs["n_events"] = int(self.n_events)

            if self.power is not None:
                h5.attrs["power"] = float(self.power)
            if nominal_power is not None:
                h5.attrs["nominal_power"] = float(nominal_power)
                h5.attrs["nominal_power_unit"] = str(nominal_power_unit)

            h5.attrs["contains_events_group"] = bool(save_events)
            h5.attrs["contains_channels_group"] = bool(save_channels)
            h5.attrs["contains_record_extra"] = bool(write_extra)

            for key, value in self.metadata.items():
                if key == "file_size_report":
                    continue
                _write_hdf5_attr(h5.attrs, key, value)

            if "file_size_report" in self.metadata:
                report_group = h5.create_group("file_size_report")
                for key, value in self.metadata["file_size_report"].items():
                    _write_hdf5_attr(report_group.attrs, key, value)

            if save_events:
                events = h5.create_group("events")

                _create_dataset(
                    events,
                    "timestamps",
                    self.timestamps,
                    compression=compression,
                    compression_opts=compression_opts,
                    shuffle=shuffle,
                )

                _create_dataset(
                    events,
                    "channels",
                    self.channels,
                    compression=compression,
                    compression_opts=compression_opts,
                    shuffle=shuffle,
                )

                if write_extra:
                    _create_dataset(
                        events,
                        "record_extra",
                        self.record_extra,
                        compression=compression,
                        compression_opts=compression_opts,
                        shuffle=shuffle,
                    )

            if save_channels:
                channel_group = h5.create_group("channels")

                for ch in self.available_channels:
                    mask = self.channels == ch

                    group = channel_group.create_group(str(int(ch)))
                    group.attrs["channel"] = int(ch)
                    group.attrs["n_events"] = int(np.count_nonzero(mask))

                    _create_dataset(
                        group,
                        "timestamps",
                        self.timestamps[mask],
                        compression=compression,
                        compression_opts=compression_opts,
                        shuffle=shuffle,
                    )

                    if write_extra:
                        _create_dataset(
                            group,
                            "record_extra",
                            self.record_extra[mask],
                            compression=compression,
                            compression_opts=compression_opts,
                            shuffle=shuffle,
                        )

            if logbook is not None:
                _write_logbook_metadata_to_open_hdf5(
                    h5,
                    logbook=logbook,
                    exp_id=_infer_exp_id(exp_id, path),
                    logbook_yaml=logbook_yaml,
                    overwrite_existing=True,
                    remove_nominal_power=nominal_power is None,
                )

    # -------------------------------------------------------------------------
    # Basic properties
    # -------------------------------------------------------------------------

    @property
    def n_events(self) -> int:
        return int(self.timestamps.size)

    @property
    def time_s(self) -> np.ndarray:
        """Return timestamps converted to seconds."""
        return self.timestamps.astype(np.float64) * self.timestamp_unit

    @property
    def available_channels(self) -> np.ndarray:
        """Return sorted unique channel labels."""
        return np.array(sorted(np.unique(self.channels)), dtype=np.uint16)

    @property
    def first_timestamp(self) -> Optional[int]:
        if self.n_events == 0:
            return None
        return int(self.timestamps[0])

    @property
    def last_timestamp(self) -> Optional[int]:
        if self.n_events == 0:
            return None
        return int(self.timestamps[-1])

    @property
    def min_timestamp(self) -> Optional[int]:
        if self.n_events == 0:
            return None
        return int(self.timestamps.min())

    @property
    def max_timestamp(self) -> Optional[int]:
        if self.n_events == 0:
            return None
        return int(self.timestamps.max())

    @property
    def duration_s(self) -> float:
        """
        Acquisition span based on max(timestamp)-min(timestamp), in seconds.
        """
        if self.n_events < 2:
            return 0.0
        return float((self.timestamps.max() - self.timestamps.min()) * self.timestamp_unit)

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    def is_time_ordered(self, *, nondecreasing: bool = True) -> bool:
        """
        Check whether timestamps are ordered in the current event sequence.

        Parameters
        ----------
        nondecreasing:
            If True, allow equal adjacent timestamps. If False, require strict
            increase.
        """
        if self.n_events < 2:
            return True
        diffs = np.diff(self.timestamps)
        if nondecreasing:
            return bool(np.all(diffs >= 0))
        return bool(np.all(diffs > 0))

    def out_of_order_report(self) -> dict[str, Any]:
        """
        Report adjacent timestamp inversions in the current event sequence.
        """
        if self.n_events < 2:
            return {
                "is_time_ordered": True,
                "n_adjacent_inversions": 0,
                "first_inversion_index": None,
            }

        inversions = np.flatnonzero(np.diff(self.timestamps) < 0)
        return {
            "is_time_ordered": bool(inversions.size == 0),
            "n_adjacent_inversions": int(inversions.size),
            "first_inversion_index": None if inversions.size == 0 else int(inversions[0]),
        }

    def count_rates(self) -> dict[int, float]:
        """
        Return count rate per channel in counts/s, based on duration_s.
        """
        duration = self.duration_s
        unique, counts = np.unique(self.channels, return_counts=True)
        out: dict[int, float] = {}
        for ch, n in zip(unique, counts):
            out[int(ch)] = float(n / duration) if duration > 0 else np.nan
        return out

    def summary(self) -> dict[str, Any]:
        """
        Return a compact run summary.
        """
        unique, counts = np.unique(self.channels, return_counts=True)
        per_channel = {}
        rates = self.count_rates()
        for ch, n in zip(unique, counts):
            per_channel[int(ch)] = {
                "n_events": int(n),
                "count_rate_cps": rates[int(ch)],
            }

        return {
            "n_events": self.n_events,
            "timestamp_unit_s": self.timestamp_unit,
            "first_timestamp_in_file_order": self.first_timestamp,
            "last_timestamp_in_file_order": self.last_timestamp,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
            "duration_s": self.duration_s,
            "available_channels": [int(ch) for ch in self.available_channels],
            "is_time_ordered": self.is_time_ordered(),
            "per_channel": per_channel,
        }

    def duplicate_report(self) -> dict[str, Any]:
        """
        Report exact duplicate (timestamp, channel) pairs.

        This uses integer timestamps, so it is not affected by floating-point
        precision.
        """
        if self.n_events == 0:
            return {
                "n_events": 0,
                "n_unique_timestamp_channel_pairs": 0,
                "n_repeated_timestamp_channel_pairs": 0,
                "n_extra_duplicate_events": 0,
                "max_multiplicity": 0,
            }

        pairs = np.rec.fromarrays(
            [self.timestamps, self.channels],
            names="timestamp,channel",
        )
        _, counts = np.unique(pairs, return_counts=True)
        repeated = counts[counts > 1]

        return {
            "n_events": self.n_events,
            "n_unique_timestamp_channel_pairs": int(counts.size),
            "n_repeated_timestamp_channel_pairs": int(repeated.size),
            "n_extra_duplicate_events": int(np.sum(repeated - 1)) if repeated.size else 0,
            "max_multiplicity": int(repeated.max()) if repeated.size else 1,
        }

    def record_extra_report(self) -> dict[str, Any]:
        """
        Summarize the unknown record_extra field.
        """
        if self.record_extra is None:
            return {"present": False}

        values, counts = np.unique(self.record_extra, return_counts=True)
        return {
            "present": True,
            "n_unique_values": int(values.size),
            "min": int(values.min()) if values.size else None,
            "max": int(values.max()) if values.size else None,
            "values": {int(v): int(c) for v, c in zip(values, counts)},
        }

    # -------------------------------------------------------------------------
    # Immutable-style transformations
    # -------------------------------------------------------------------------

    def with_metadata(self, **metadata_updates: Any) -> "CAENEventData":
        """Return a copy with updated metadata."""
        meta = dict(self.metadata)
        meta.update(metadata_updates)
        return replace(self, metadata=meta)

    def select_channels(self, channels: Sequence[int]) -> "CAENEventData":
        """
        Return a copy containing only selected channels.

        Event order is preserved relative to the current object.
        """
        selected = np.asarray(channels, dtype=np.uint16)
        mask = np.isin(self.channels, selected)
        return self._copy_by_mask(
            mask,
            metadata_update={"selection": {"channels": [int(ch) for ch in selected]}},
        )

    def select_time_window(self, *, t_min_s: Optional[float] = None, t_max_s: Optional[float] = None) -> "CAENEventData":
        """
        Return a copy containing events in [t_min_s, t_max_s).

        The limits are expressed in physical seconds.
        Event order is preserved relative to the current object.
        """
        mask = np.ones(self.n_events, dtype=bool)

        if t_min_s is not None:
            min_ts = int(np.floor(t_min_s / self.timestamp_unit))
            mask &= self.timestamps >= min_ts
        if t_max_s is not None:
            max_ts = int(np.ceil(t_max_s / self.timestamp_unit))
            mask &= self.timestamps < max_ts

        return self._copy_by_mask(
            mask,
            metadata_update={"selection": {"t_min_s": t_min_s, "t_max_s": t_max_s}},
        )

    def sort_by_timestamp(self, *, stable: bool = True) -> "CAENEventData":
        """
        Return a new object sorted by timestamp.

        The original object is not modified.
        """
        kind = "mergesort" if stable else "quicksort"
        order = np.argsort(self.timestamps, kind=kind)
        return self._copy_by_indices(
            order,
            metadata_update={"sorted_by_timestamp": True, "stable_sort": bool(stable)},
        )

    def remove_exact_duplicates(self) -> "CAENEventData":
        """
        Remove exact duplicate (timestamp, channel) pairs.

        The first occurrence in the current object order is preserved.
        """
        if self.n_events == 0:
            return self

        pairs = np.rec.fromarrays(
            [self.timestamps, self.channels],
            names="timestamp,channel",
        )
        _, first_indices = np.unique(pairs, return_index=True)
        first_indices = np.sort(first_indices)
        return self._copy_by_indices(
            first_indices,
            metadata_update={"exact_duplicates_removed": True},
        )

    def split_by_channel(self) -> dict[int, np.ndarray]:
        """
        Return {channel: timestamps_for_channel}.

        The timestamps are in the same relative order as the current object;
        they are not sorted unless the object has already been sorted.
        """
        out: dict[int, np.ndarray] = {}
        for ch in self.available_channels:
            out[int(ch)] = self.timestamps[self.channels == ch]
        return out

    def get_channel_timestamps(self, channel: int, *, sort: bool = False) -> np.ndarray:
        """
        Return raw timestamps for one channel.
        """
        ts = self.timestamps[self.channels == int(channel)]
        return np.sort(ts) if sort else ts

    def get_channel_time_s(self, channel: int, *, sort: bool = False) -> np.ndarray:
        """
        Return timestamps for one channel converted to seconds.
        """
        return self.get_channel_timestamps(channel, sort=sort).astype(np.float64) * self.timestamp_unit

    # -------------------------------------------------------------------------
    # Internal copy helpers
    # -------------------------------------------------------------------------

    def _copy_by_mask(self, mask: np.ndarray, *, metadata_update: Optional[dict[str, Any]] = None,) -> "CAENEventData":
        return self._copy_by_indices(np.flatnonzero(mask), metadata_update=metadata_update)

    def _copy_by_indices(self, indices: np.ndarray, *, metadata_update: Optional[dict[str, Any]] = None) -> "CAENEventData":
        meta = dict(self.metadata)
        if metadata_update:
            meta.update(metadata_update)

        record_extra = None
        if self.record_extra is not None:
            record_extra = self.record_extra[indices]

        return CAENEventData(
            timestamps=self.timestamps[indices],
            channels=self.channels[indices],
            record_extra=record_extra,
            timestamp_unit=self.timestamp_unit,
            metadata=meta,
        )

# =============================================================================
# HDF5 helper functions
# =============================================================================

def _create_resizable_or_fixed_dataset(group: Any, name: str, *, shape: tuple[int, ...], dtype: Any, chunk_events: int, compression: Optional[str], compression_opts: Optional[int], shuffle: bool,) -> Any:
    """
    Create a fixed-size HDF5 dataset with chunking suitable for large sequential writes.
    """
    n = int(shape[0])
    chunk = min(int(chunk_events), max(n, 1))

    kwargs: dict[str, Any] = {
        "shape": shape,
        "dtype": dtype,
        "chunks": (chunk,),
        "shuffle": shuffle,
    }

    if compression is not None:
        kwargs["compression"] = compression
        kwargs["compression_opts"] = compression_opts

    return group.create_dataset(name, **kwargs)

def _create_dataset(group: Any, name: str, data: np.ndarray, *, compression: Optional[str], compression_opts: Optional[int], shuffle: bool) -> None:
    kwargs: dict[str, Any] = {
        "data": data,
        "shuffle": shuffle,
    }
    if compression is not None:
        kwargs["compression"] = compression
        kwargs["compression_opts"] = compression_opts
    group.create_dataset(name, **kwargs)


def _write_r77_input_report(group: Any, info: _R77InputFile) -> None:
    for key, value in info.size_report.items():
        _write_hdf5_attr(group.attrs, key, value)
    _write_hdf5_attr(group.attrs, "record_format", info.record_format)
    _write_hdf5_attr(group.attrs, "record_size_bytes", info.record_size)
    if info.channel is not None:
        _write_hdf5_attr(group.attrs, "single_channel", int(info.channel))


def _load_logbook_metadata(logbook_yaml: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyYAML is required for logbook metadata support.") from exc

    with open(logbook_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid logbook metadata YAML: {logbook_yaml}")

    return data


def _infer_exp_id(exp_id: Optional[str], hdf5_path: str | Path) -> str:
    if exp_id:
        return str(exp_id)
    return Path(hdf5_path).parent.name


def _resolve_experiment_dir(
    experiment_dir: str | Path,
    *,
    data_root: Optional[str | Path],
) -> Path:
    path = Path(experiment_dir)
    if path.is_dir():
        return path

    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(Path(data_root) / path)
    candidates.append(Path("data") / path)

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    if candidates:
        return candidates[0]
    return path


def _resolve_logbook_metadata(
    logbook: dict[str, Any],
    exp_id: str,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    experiments = logbook.get("experiments", {})
    if exp_id not in experiments:
        raise KeyError(f"Experiment {exp_id!r} not found in logbook metadata")

    experiment = dict(experiments[exp_id] or {})
    detector_setup_id = experiment.get("detector_setup")
    detector_setups = logbook.get("detector_setups", {})
    detector_setup = {}
    if detector_setup_id is not None:
        detector_setup = dict(detector_setups.get(detector_setup_id, {}) or {})

    measurement = dict(experiment.get("measurement") or {})

    root_attrs = {
        "exp_id": exp_id,
        "date": experiment.get("date"),
        "time": experiment.get("time"),
        "detector_setup": detector_setup_id,
        "detector_setup_description": _strip_multiline(detector_setup.get("description")),
        "objective": _strip_multiline(experiment.get("objective")),
        "notes": _strip_multiline(experiment.get("notes")),
        "mode": measurement.get("mode"),
        "subcriticality": measurement.get("subcriticality"),
        "reactivity_pcm": measurement.get("reactivity_pcm"),
        "start_time": measurement.get("start_time"),
        "end_time": measurement.get("end_time"),
        "cr1_cr2_height_mm": measurement.get("cr1_cr2_height_mm"),
        "reactor_power_w": measurement.get("reactor_power_w"),
        "reactor_power_unit": "W",
        "lin_vi_a": measurement.get("lin_vi_a"),
        "lin_vi_unit": "A",
    }

    channels: dict[int, dict[str, Any]] = {}
    for channel_id, channel_metadata in (detector_setup.get("channels") or {}).items():
        channel = int(channel_id)
        channels[channel] = dict(channel_metadata or {})
        channels[channel]["detector_setup"] = detector_setup_id
        channels[channel]["caen_channel"] = channel

    for channel_id, cps in (experiment.get("channel_count_rates_cps") or {}).items():
        channel = int(channel_id)
        if channel not in channels:
            channels[channel] = {
                "detector_setup": detector_setup_id,
                "caen_channel": channel,
            }
        if cps is not None:
            channels[channel]["count_rate_logbook_cps"] = float(cps)

    return root_attrs, channels


def _strip_multiline(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip()
    return value


def _write_logbook_metadata_to_open_hdf5(
    h5: Any,
    *,
    logbook: dict[str, Any],
    exp_id: str,
    logbook_yaml: str | Path,
    overwrite_existing: bool,
    remove_nominal_power: bool,
) -> dict[str, Any]:
    root_attrs, channel_metadata = _resolve_logbook_metadata(logbook, exp_id)

    root_attrs = dict(root_attrs)
    root_attrs["logbook_metadata_applied"] = True
    root_attrs["logbook_metadata_file"] = str(logbook_yaml)
    root_attrs["logbook_metadata_channel_count"] = int(len(channel_metadata))

    if remove_nominal_power and root_attrs.get("reactor_power_w") is not None:
        _delete_hdf5_attrs(
            h5.attrs,
            [
                "nominal_power",
                "nominal_power_unit",
            ],
        )

    for key, value in root_attrs.items():
        _write_hdf5_attr_if_needed(
            h5.attrs,
            key,
            value,
            overwrite_existing=overwrite_existing,
        )

    available_channels: list[int] = []
    written_channels: list[int] = []
    channels_without_logbook: list[int] = []

    channels_group = h5.get("channels")
    if channels_group is not None:
        for group_name, group in channels_group.items():
            if h5py is not None and not isinstance(group, h5py.Group):
                continue

            channel = _channel_id_from_hdf5_group_name(group_name)
            if channel is None:
                continue

            available_channels.append(channel)
            metadata = channel_metadata.get(channel)

            if metadata is None:
                channels_without_logbook.append(channel)
                _write_hdf5_attr_if_needed(
                    group.attrs,
                    "logbook_metadata_found",
                    False,
                    overwrite_existing=overwrite_existing,
                )
                continue

            for key, value in metadata.items():
                _write_hdf5_attr_if_needed(
                    group.attrs,
                    key,
                    value,
                    overwrite_existing=overwrite_existing,
                )
            _write_hdf5_attr_if_needed(
                group.attrs,
                "logbook_metadata_found",
                True,
                overwrite_existing=overwrite_existing,
            )
            written_channels.append(channel)

    metadata_channels = sorted(channel_metadata)
    missing_from_hdf5 = sorted(set(metadata_channels) - set(available_channels))
    channels_without_logbook = sorted(channels_without_logbook)

    _write_hdf5_attr_if_needed(
        h5.attrs,
        "logbook_metadata_channels",
        metadata_channels,
        overwrite_existing=overwrite_existing,
    )
    _write_hdf5_attr_if_needed(
        h5.attrs,
        "logbook_metadata_channels_written",
        sorted(written_channels),
        overwrite_existing=overwrite_existing,
    )
    _write_hdf5_attr_if_needed(
        h5.attrs,
        "logbook_metadata_channels_missing_from_hdf5",
        missing_from_hdf5,
        overwrite_existing=overwrite_existing,
    )
    _write_hdf5_attr_if_needed(
        h5.attrs,
        "logbook_metadata_channels_without_logbook",
        channels_without_logbook,
        overwrite_existing=overwrite_existing,
    )

    return {
        "exp_id": exp_id,
        "detector_setup": root_attrs.get("detector_setup"),
        "channels_in_logbook": metadata_channels,
        "channels_written": sorted(written_channels),
        "channels_missing_from_hdf5": missing_from_hdf5,
        "channels_without_logbook": channels_without_logbook,
    }


def _channel_id_from_hdf5_group_name(group_name: str) -> Optional[int]:
    name = str(group_name)
    if name.lower().startswith("ch"):
        name = name[2:]
    try:
        return int(name)
    except ValueError:
        return None


def _write_hdf5_attr_if_needed(
    attrs: Any,
    key: str,
    value: Any,
    *,
    overwrite_existing: bool,
) -> None:
    if overwrite_existing or key not in attrs:
        _write_hdf5_attr(attrs, key, value)


def _delete_hdf5_attrs(attrs: Any, keys: Sequence[str]) -> None:
    for key in keys:
        if key in attrs:
            del attrs[key]


def _write_hdf5_attr(attrs: Any, key: str, value: Any) -> None:
    """
    Write simple HDF5 attributes robustly.
    """
    if value is None:
        return
    if isinstance(value, (str, int, float, bool, np.integer, np.floating, np.bool_)):
        attrs[key] = value
    elif isinstance(value, (list, tuple)):
        try:
            attrs[key] = value
        except TypeError:
            attrs[key] = str(value)
    else:
        attrs[key] = str(value)


def _hdf5_attr_to_python(value: Any) -> Any:
    """Convert common HDF5 attribute scalars to Python types."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    return value


# =============================================================================
# Minimal smoke-test usage
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Decode CAEN .r77 file to HDF5.")
    parser.add_argument("input_r77", help="Input .r77 file")
    parser.add_argument("output_h5", help="Output HDF5 file")
    parser.add_argument("--timestamp-unit", type=float, default=R77_TIMESTAMP_UNIT_DEFAULT)
    parser.add_argument("--header-size", type=int, default=R77_HEADER_SIZE_DEFAULT)
    parser.add_argument("--no-channel-split", action="store_true")
    parser.add_argument("--compression", default="gzip")
    parser.add_argument("--compression-opts", type=int, default=4)

    args = parser.parse_args()

    data = CAENEventData.from_r77(
        args.input_r77,
        timestamp_unit=args.timestamp_unit,
        header_size=args.header_size,
    )

    print("Summary:")
    print(data.summary())
    print("Duplicate report:")
    print(data.duplicate_report())
    print("record_extra report:")
    print(data.record_extra_report())

    data.to_hdf5(
        args.output_h5,
        save_channels=not args.no_channel_split,
        compression=args.compression,
        compression_opts=args.compression_opts,
    )

    print(f"Wrote {args.output_h5}")
