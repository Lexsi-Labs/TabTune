"""Streaming prediction over data that does not fit in memory.

:func:`iter_frames` reads a source in row batches without loading it whole:

* a ``DataFrame`` / ndarray (sliced),
* a CSV / TSV file (``pandas.read_csv(chunksize=...)``, gzip etc. by suffix),
* a Parquet file or directory (``pyarrow.parquet.ParquetFile.iter_batches``,
  only the requested columns are decoded),
* any iterable of DataFrames (re-batched to ``batch_rows``).

:func:`predict_stream` feeds each batch to a predictor and writes the
predictions incrementally (CSV appends, a Parquet ``ParquetWriter`` or an open
text stream such as ``sys.stdout``), logging throughput (rows/s) and the ETA.

Pipelining (``prefetch >= 1``, the default is 2): a reader thread reads and
parses up to ``prefetch`` batches ahead while the calling thread predicts, and
a writer thread writes the previous outputs, so I/O overlaps compute::

    reader thread  --(queue, maxsize=prefetch)-->  compute (caller)  --(queue)-->  writer thread

Order is preserved (one reader, one compute stage, one writer, FIFO queues);
an exception in any stage stops the other two promptly (the queues are polled
with short timeouts against a shared stop flag) and is re-raised in the
caller, and every thread is joined before :func:`predict_stream` returns.
``prefetch=0`` runs the three stages sequentially in the calling thread.
Peak memory is about ``2 x prefetch + 2`` batches plus the model, whatever the
file size. :class:`StreamReport` records the time spent in each stage and how
much of it the pipeline hid.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["iter_frames", "count_rows", "predict_stream", "StreamReport", "PredictionWriter",
           "run_stages"]

_CSV_SUFFIXES = (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".csv.bz2", ".csv.zip", ".csv.xz")
_PARQUET_SUFFIXES = (".parquet", ".pq", ".parq")


def _kind(path: str | os.PathLike) -> str:
    p = str(path).lower()
    if p.endswith(_PARQUET_SUFFIXES) or (os.path.isdir(p) and any(
            f.lower().endswith(_PARQUET_SUFFIXES) for f in os.listdir(p))):
        return "parquet"
    if p.endswith(_CSV_SUFFIXES):
        return "csv"
    raise ValueError(f"cannot tell the format of {path!r}: use a .csv/.tsv or .parquet suffix")


def _sep(path: str) -> str:
    return "\t" if ".tsv" in str(path).lower() else ","


def count_rows(source: Any) -> int | None:
    """Row count of ``source`` if it is cheap to know (frames, Parquet metadata, CSV lines)."""
    if hasattr(source, "shape") and len(getattr(source, "shape", ())) == 2:
        return int(source.shape[0])
    if isinstance(source, (str, os.PathLike)):
        kind = _kind(source)
        if kind == "parquet":
            import pyarrow.dataset as ds

            return int(ds.dataset(str(source), format="parquet").count_rows())
        if str(source).lower().endswith((".csv", ".tsv", ".txt")):
            n, last = 0, b""
            with open(source, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    n += block.count(b"\n")
                    last = block[-1:]
            if not last:
                return 0
            lines = n + (0 if last == b"\n" else 1)
            return max(lines - 1, 0)  # minus the header (quoted newlines make this an estimate)
    return None


def _rebatch(frames: Iterable[pd.DataFrame], batch_rows: int) -> Iterator[pd.DataFrame]:
    buf: list[pd.DataFrame] = []
    size = 0
    for frame in frames:
        frame = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
        while len(frame):
            take = min(batch_rows - size, len(frame))
            buf.append(frame.iloc[:take])
            size += take
            frame = frame.iloc[take:]
            if size >= batch_rows:
                yield pd.concat(buf, ignore_index=True) if len(buf) > 1 else buf[0]
                buf, size = [], 0
    if buf:
        yield pd.concat(buf, ignore_index=True) if len(buf) > 1 else buf[0]


def iter_frames(source: Any, batch_rows: int = 100_000,
                columns: Sequence[str] | None = None) -> Iterator[pd.DataFrame]:
    """Yield ``source`` as DataFrames of at most ``batch_rows`` rows.

    Args:
        source: DataFrame, ndarray, CSV/TSV/Parquet path, or an iterable of
            DataFrames.
        batch_rows: Rows per yielded frame.
        columns: Columns to read (Parquet decodes only these; CSV uses
            ``usecols``); ``None`` reads all.
    """
    if batch_rows < 1:
        raise ValueError("batch_rows must be >= 1")
    cols = list(columns) if columns is not None else None
    if isinstance(source, pd.DataFrame):
        frame = source if cols is None else source[cols]
        for start in range(0, len(frame), batch_rows):
            yield frame.iloc[start:start + batch_rows]
        return
    if isinstance(source, np.ndarray):
        frame = pd.DataFrame(source if source.ndim == 2 else source.reshape(-1, 1))
        yield from iter_frames(frame, batch_rows, cols)
        return
    if isinstance(source, (str, os.PathLike)):
        kind = _kind(source)
        if kind == "parquet":
            import pyarrow.dataset as ds

            dataset = ds.dataset(str(source), format="parquet")
            for batch in dataset.to_batches(columns=cols, batch_size=batch_rows):
                if batch.num_rows:
                    yield batch.to_pandas()
            return
        reader = pd.read_csv(source, chunksize=batch_rows, usecols=cols, sep=_sep(str(source)))
        with reader:
            for frame in reader:
                yield frame
        return
    if isinstance(source, Iterable):
        frames = (f if cols is None else f[cols] for f in source)
        yield from _rebatch(frames, batch_rows)
        return
    raise TypeError(f"cannot stream from {type(source).__name__}")


class PredictionWriter:
    """Append prediction batches to a CSV / Parquet file or a text stream.

    The first batch fixes the schema; later Parquet batches are cast to it.
    """

    def __init__(self, target: Any) -> None:
        self.target = target
        self.rows = 0
        self._writer = None
        self._schema = None
        self._kind = None
        if target is None:
            self._kind = "memory"
            self._parts: list[pd.DataFrame] = []
        elif hasattr(target, "write") and not isinstance(target, (str, os.PathLike)):
            self._kind = "stream"
        else:
            kind = _kind(target)
            self._kind = kind
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            if kind == "csv" and os.path.exists(target):
                os.remove(target)

    def write(self, frame: pd.DataFrame) -> None:
        if self._kind == "memory":
            self._parts.append(frame)
        elif self._kind == "stream":
            frame.to_csv(self.target, index=False, header=self.rows == 0)
        elif self._kind == "csv":
            frame.to_csv(self.target, index=False, header=self.rows == 0, mode="a",
                         sep=_sep(str(self.target)))
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(frame, preserve_index=False)
            if self._writer is None:
                self._schema = table.schema
                self._writer = pq.ParquetWriter(str(self.target), self._schema)
            elif table.schema != self._schema:
                table = table.cast(self._schema)
            self._writer.write_table(table)
        self.rows += len(frame)

    def close(self) -> pd.DataFrame | None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._kind == "memory":
            return pd.concat(self._parts, ignore_index=True) if self._parts else pd.DataFrame()
        return None


@dataclass
class StreamReport:
    """Outcome of :func:`predict_stream`.

    Attributes:
        rows: Rows predicted.
        batches: Batches processed.
        seconds: Wall time.
        rows_per_second: Throughput (``rows / seconds``).
        output: Where predictions went (path, stream repr or ``None``).
        predictions: The predictions frame when no output was given.
        columns: Output column names.
        read_seconds: Time spent reading / parsing batches (reader stage).
        compute_seconds: Time spent predicting (compute stage).
        write_seconds: Time spent writing outputs (writer stage).
        prefetch: Pipeline depth used (0: sequential).
    """

    rows: int = 0
    batches: int = 0
    seconds: float = 0.0
    rows_per_second: float = 0.0
    output: Any = None
    predictions: pd.DataFrame | None = None
    columns: list[str] = field(default_factory=list)
    read_seconds: float = 0.0
    compute_seconds: float = 0.0
    write_seconds: float = 0.0
    prefetch: int = 0

    @property
    def stage_seconds(self) -> float:
        """Sum of the three stage times (the wall time of a sequential run)."""
        return self.read_seconds + self.compute_seconds + self.write_seconds

    @property
    def overlap(self) -> float:
        """Fraction of the stage time hidden by pipelining: ``1 - seconds / stage_seconds``."""
        total = self.stage_seconds
        return max(0.0, 1.0 - self.seconds / total) if total > 0 else 0.0

    @property
    def bottleneck(self) -> str:
        """The slowest stage (``'read'``, ``'compute'`` or ``'write'``)."""
        times = {"read": self.read_seconds, "compute": self.compute_seconds,
                 "write": self.write_seconds}
        return max(times, key=times.get)

    def __str__(self) -> str:
        text = (f"{self.rows:,} rows in {self.seconds:.2f}s "
                f"({self.rows_per_second:,.0f} rows/s, {self.batches} batches)")
        if self.stage_seconds > 0:
            text += (f"; read {self.read_seconds:.2f}s, compute {self.compute_seconds:.2f}s, "
                     f"write {self.write_seconds:.2f}s")
            if self.prefetch:
                text += f", {100 * self.overlap:.0f}% overlapped (prefetch={self.prefetch})"
        return text


def _fmt_eta(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "?"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def _to_frame(pred: Any, method: str, classes: Sequence | None) -> pd.DataFrame:
    if isinstance(pred, pd.DataFrame):
        return pred.reset_index(drop=True)
    arr = np.asarray(pred)
    if method == "predict_proba" or arr.ndim == 2:
        k = arr.shape[1]
        names = [f"proba_{c}" for c in (classes if classes is not None and len(classes) == k
                                        else range(k))]
        return pd.DataFrame(arr, columns=names)
    return pd.DataFrame({"prediction": arr})


# ----------------------------------------------------------------- the stage engine
_END = object()
_POLL = 0.05


def _close(it: Any) -> None:
    close = getattr(it, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - best effort cleanup
            logger.debug("[Scale] closing the stream source failed", exc_info=True)


def run_stages(
    batches: Iterable[Any],
    compute: Callable[[Any], Any],
    write: Callable[[Any], Any],
    *,
    prefetch: int = 2,
    on_batch: Callable[[Any, Any], Any] | None = None,
) -> tuple[float, float, float]:
    """Run ``read -> compute -> write`` over ``batches``, pipelined when ``prefetch >= 1``.

    ``batches`` is iterated in a reader thread (so parsing a file happens
    there), ``compute`` runs in the calling thread and ``write`` in a writer
    thread; bounded queues of ``prefetch`` items connect them and keep the
    order. ``on_batch(batch, output)`` runs in the calling thread right after
    each ``compute`` (progress / logging). The first exception of any stage
    stops the others and is re-raised here once every thread has exited.

    Args:
        batches: Iterable of input batches (generators are closed at the end).
        compute: ``batch -> output``.
        write: ``output -> None``.
        prefetch: Queue depth; ``0`` runs everything sequentially here.
        on_batch: Optional callback after each computed batch.

    Returns:
        ``(read_seconds, compute_seconds, write_seconds)`` summed per stage.
    """
    if prefetch < 0:
        raise ValueError("prefetch must be >= 0")
    if prefetch == 0:
        read_s = compute_s = write_s = 0.0
        it = iter(batches)
        try:
            while True:
                t0 = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    break
                t1 = time.perf_counter()
                out = compute(batch)
                t2 = time.perf_counter()
                if on_batch is not None:
                    on_batch(batch, out)
                t3 = time.perf_counter()
                write(out)
                read_s += t1 - t0
                compute_s += t2 - t1
                write_s += time.perf_counter() - t3
        finally:
            _close(it)
        return read_s, compute_s, write_s

    stop = threading.Event()
    errors: list[BaseException] = []
    lock = threading.Lock()
    inbox: queue.Queue = queue.Queue(maxsize=prefetch)
    outbox: queue.Queue = queue.Queue(maxsize=prefetch)
    times = {"read": 0.0, "write": 0.0}

    def fail(exc: BaseException) -> None:
        with lock:
            errors.append(exc)
        stop.set()

    def put(q: queue.Queue, item: Any) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=_POLL)
                return True
            except queue.Full:
                continue
        return False

    def reader() -> None:
        it = None
        try:
            it = iter(batches)
            while not stop.is_set():
                t0 = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    break
                times["read"] += time.perf_counter() - t0
                if not put(inbox, batch):
                    return
            put(inbox, _END)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            fail(exc)
        finally:
            if it is not None:
                _close(it)

    def writer() -> None:
        try:
            while not stop.is_set():
                try:
                    out = outbox.get(timeout=_POLL)
                except queue.Empty:
                    continue
                if out is _END:
                    return
                t0 = time.perf_counter()
                write(out)
                times["write"] += time.perf_counter() - t0
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            fail(exc)

    def raise_first() -> None:
        with lock:
            if errors:
                raise errors[0]

    threads = [threading.Thread(target=reader, name="tabtune-stream-reader", daemon=True),
               threading.Thread(target=writer, name="tabtune-stream-writer", daemon=True)]
    for t in threads:
        t.start()
    compute_s = 0.0
    try:
        while True:
            raise_first()
            try:
                batch = inbox.get(timeout=_POLL)
            except queue.Empty:
                continue
            if batch is _END:
                break
            t0 = time.perf_counter()
            out = compute(batch)
            compute_s += time.perf_counter() - t0
            if on_batch is not None:
                on_batch(batch, out)
            if not put(outbox, out):
                break
        raise_first()
        put(outbox, _END)
        while threads[1].is_alive():
            threads[1].join(timeout=_POLL)
            raise_first()
        raise_first()
    except BaseException:
        stop.set()
        raise
    finally:
        stop.set()
        for t in threads:
            t.join()
    return times["read"], compute_s, times["write"]


def predict_stream(
    predictor: Any,
    source: Any,
    output: Any = None,
    *,
    method: str = "predict",
    batch_rows: int = 100_000,
    columns: Sequence[str] | None = None,
    keep_columns: Sequence[str] = (),
    classes: Sequence | None = None,
    total_rows: int | None = None,
    log_every: float = 5.0,
    progress: Callable[[int, int | None, float], Any] | None = None,
    prefetch: int = 2,
) -> StreamReport:
    """Predict ``source`` batch by batch and write the predictions incrementally.

    Args:
        predictor: Object with ``predict`` / ``predict_proba`` (a
            :class:`~tabtune.scale.ScaledModel`, pipeline or estimator), or a
            callable ``DataFrame -> array``.
        source: See :func:`iter_frames`.
        output: ``.csv`` / ``.parquet`` path, an open text stream
            (``sys.stdout``), or ``None`` to collect the predictions in memory
            (returned as ``report.predictions``).
        method: ``'predict'`` or ``'predict_proba'``.
        batch_rows: Rows read and predicted per batch (I/O granularity; the
            model may further chunk each batch).
        columns: Feature columns passed to the model (default: every column
            except ``keep_columns``).
        keep_columns: Source columns copied to the output next to the
            predictions (ids, keys).
        classes: Labels used to name ``proba_<label>`` columns (default:
            ``predictor.classes_``).
        total_rows: Rows in the source, for the ETA (looked up cheaply when
            ``None``).
        log_every: Seconds between progress log lines.
        progress: Optional callback ``(rows_done, total_rows, rows_per_s)``.
        prefetch: Batches read ahead / waiting to be written (reader and
            writer threads, see the module docstring); ``0`` is sequential.
    """
    if method not in ("predict", "predict_proba"):
        raise ValueError("method must be 'predict' or 'predict_proba'")
    fn = predictor if callable(predictor) and not hasattr(predictor, method) else \
        getattr(predictor, method)
    if classes is None:
        classes = getattr(predictor, "classes_", None)
    keep = list(keep_columns)
    read_cols = None
    if columns is not None:
        read_cols = list(dict.fromkeys(list(columns) + keep))
    if total_rows is None:
        try:
            total_rows = count_rows(source)
        except Exception:  # noqa: BLE001 - ETA only
            total_rows = None
    writer = PredictionWriter(output)
    report = StreamReport(output=output if isinstance(output, (str, os.PathLike, type(None)))
                          else repr(output), prefetch=int(prefetch))

    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        feats = frame[list(columns)] if columns is not None else (
            frame.drop(columns=keep) if keep else frame)
        out = _to_frame(fn(feats), method, classes)
        if len(out) != len(frame):
            raise ValueError(f"predictor returned {len(out)} rows for a batch of {len(frame)}")
        if keep:
            out = pd.concat([frame[keep].reset_index(drop=True), out], axis=1)
        return out

    meter = _Progress(report, total_rows, log_every, progress)
    try:
        times = run_stages(iter_frames(source, batch_rows, read_cols), compute, writer.write,
                           prefetch=prefetch, on_batch=lambda _b, out: meter.update(len(out),
                                                                                    out))
    finally:
        collected = writer.close()
    report.read_seconds, report.compute_seconds, report.write_seconds = times
    report.seconds = time.perf_counter() - meter.t0
    report.rows_per_second = report.rows / max(report.seconds, 1e-9)
    if collected is not None:
        report.predictions = collected
    logger.info("[Scale] stream done: %s", report)
    return report


class _Progress:
    """Rows / batches bookkeeping and the throughput + ETA log line."""

    def __init__(self, report: StreamReport, total_rows: int | None, log_every: float,
                 progress: Callable[[int, int | None, float], Any] | None,
                 unit: str = "rows") -> None:
        self.report = report
        self.total = total_rows
        self.log_every = log_every
        self.progress = progress
        self.unit = unit
        self.t0 = self.last = time.perf_counter()

    def update(self, rows: int, out: pd.DataFrame | None = None, done: int | None = None) -> None:
        report = self.report
        report.rows += int(rows)
        report.batches += 1
        if out is not None and not report.columns:
            report.columns = list(out.columns)
        done = report.rows if done is None else int(done)
        now = time.perf_counter()
        rate = done / max(now - self.t0, 1e-9)
        if self.progress is not None:
            self.progress(done, self.total, rate)
        if now - self.last >= self.log_every:
            self.last = now
            if self.total:
                eta = (self.total - done) / max(rate, 1e-9)
                logger.info("[Scale] stream: %s/%s %s (%.1f%%), %s %s/s, ETA %s", f"{done:,}",
                            f"{self.total:,}", self.unit, 100.0 * done / self.total,
                            f"{rate:,.0f}", self.unit, _fmt_eta(eta))
            else:
                logger.info("[Scale] stream: %s %s, %s %s/s", f"{done:,}", self.unit,
                            f"{rate:,.0f}", self.unit)
