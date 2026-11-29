from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from brynse.models import (
    SegmentByteRange,
    SegmentWritePlan,
    SplitDecision,
    SplitKind,
)


class EncodedByteSource(Protocol):
    """Readable encoded-byte source addressed by absolute offsets."""

    @property
    def end_offset(self) -> int:
        """Absolute offset immediately after the newest available byte."""

    def contains(self, start: int, end: int) -> bool:
        """Return whether the complete half-open span is available."""

    def read(self, start: int, end: int) -> bytes:
        """Return one absolute half-open byte range."""


class SegmentRangePlanner:
    """Build overlapping encoded-byte ranges from one split decision."""

    def plan(
        self,
        *,
        previous_start_offset: int,
        next_end_offset: int,
        decision: SplitDecision,
        crossfade_unowned: bool = False,
    ) -> SegmentWritePlan:
        if previous_start_offset < 0:
            raise ValueError("previous_start_offset must be non-negative")
        if next_end_offset <= previous_start_offset:
            raise ValueError("next_end_offset must be greater than previous_start_offset")

        if decision.kind is SplitKind.NO_BOUNDARY:
            raise ValueError("NO_BOUNDARY cannot produce a segment write plan")

        if decision.incoming_start is None or decision.outgoing_end is None:
            raise ValueError("split decision requires concrete offsets")

        if not (previous_start_offset < decision.outgoing_end <= next_end_offset):
            raise ValueError("outgoing_end lies outside the writable range")

        if not (previous_start_offset <= decision.incoming_start < next_end_offset):
            raise ValueError("incoming_start lies outside the writable range")

        if decision.kind is SplitKind.CROSSFADE and crossfade_unowned:
            # Encoded bytes inside a crossfade contain *both* sources mixed.
            # Retain them once, without assigning the mixture to either track.
            return SegmentWritePlan(
                outgoing=SegmentByteRange(
                    start_offset=previous_start_offset,
                    end_offset=decision.incoming_start,
                ),
                unowned=SegmentByteRange(
                    start_offset=decision.incoming_start,
                    end_offset=decision.outgoing_end,
                ),
                incoming=SegmentByteRange(
                    start_offset=decision.outgoing_end,
                    end_offset=next_end_offset,
                ),
            )

        return SegmentWritePlan(
            outgoing=SegmentByteRange(
                start_offset=previous_start_offset,
                end_offset=decision.outgoing_end,
            ),
            incoming=SegmentByteRange(
                start_offset=decision.incoming_start,
                end_offset=next_end_offset,
            ),
            unowned=(
                SegmentByteRange(
                    start_offset=decision.outgoing_end,
                    end_offset=decision.incoming_start,
                )
                if decision.incoming_start > decision.outgoing_end
                else None
            ),
        )


class EncodedSegmentWriter:
    """Materialize frame-aligned encoded ranges without transcoding."""

    def iter_range(
        self,
        *,
        source: EncodedByteSource,
        byte_range: SegmentByteRange,
        chunk_size: int = 64 * 1024,
    ) -> Iterator[bytes]:
        """Yield one retained encoded range using bounded reads."""

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if not source.contains(
            byte_range.start_offset,
            byte_range.end_offset,
        ):
            raise ValueError("requested segment range is not fully retained")

        current = byte_range.start_offset

        while current < byte_range.end_offset:
            chunk_end = min(
                current + chunk_size,
                byte_range.end_offset,
            )
            chunk = source.read(current, chunk_end)
            expected_size = chunk_end - current

            if len(chunk) != expected_size:
                raise RuntimeError(
                    "encoded byte source returned unexpected chunk size: "
                    f"{len(chunk)} != {expected_size}"
                )

            yield chunk
            current = chunk_end

    def write_range(
        self,
        *,
        source: EncodedByteSource,
        byte_range: SegmentByteRange,
    ) -> bytes:
        if not source.contains(byte_range.start_offset, byte_range.end_offset):
            raise ValueError("requested segment range is not fully retained")
        return source.read(byte_range.start_offset, byte_range.end_offset)


class SegmentFileWriteError(RuntimeError):
    """Raised when an encoded segment cannot be persisted safely."""


class SegmentFileWriter:
    """Persist encoded segment bytes atomically without transcoding."""

    _EXTENSIONS = {
        "mp3": ".mp3",
        "aac": ".aac",
    }

    def extension_for_codec(self, codec: str) -> str:
        normalized = codec.strip().lower()
        try:
            return self._EXTENSIONS[normalized]
        except KeyError as exc:
            raise ValueError(f"unsupported codec for segment file: {codec}") from exc

    def write(
        self,
        *,
        directory: Path,
        stem: str,
        codec: str,
        data: bytes,
    ) -> Path:
        import os
        import tempfile
        from contextlib import suppress

        from brynse._recoverable_publication import (
            PublicationDurabilityError,
            ensure_private_recovery_directory,
            publish_private_file,
        )

        if not stem or not stem.strip():
            raise ValueError("stem must not be empty")
        if not data:
            raise ValueError("data must not be empty")

        extension = self.extension_for_codec(codec)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stem}{extension}"
        temp_path: Path | None = None
        complete = False

        try:
            directory = directory.resolve(strict=True)
            private_dir = ensure_private_recovery_directory(directory)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=private_dir,
                prefix=".brynse-file-",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            complete = True

            return publish_private_file(
                temp_path=temp_path,
                directory=directory,
                stem=stem,
                extension=extension,
            )
        except PublicationDurabilityError:
            raise
        except OSError as exc:
            if temp_path is not None and not complete:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)
            raise SegmentFileWriteError(
                f"failed to write segment file: {target}; "
                f"completed staging: {temp_path if complete else 'not available'}; {exc}"
            ) from exc


class SegmentFinalizeError(RuntimeError):
    """Raised when an encoded segment cannot be finalized safely."""


class SegmentRemuxError(SegmentFinalizeError):
    """FFmpeg rejected the encoded segment or produced no output."""


def _remux_failure(codec: str, returncode: int, error: str) -> SegmentFinalizeError:
    """Recover only recognized input rejection; unknown process failures stay fatal."""
    import re

    lines = [
        re.sub(r"^\[[^\]\n]+ @ 0x[0-9a-fA-F]+\]\s*", "", line.strip())
        for line in error.splitlines()
        if line.strip()
    ]
    input_rejection = False
    for line in lines:
        if line in (
            "Failed to find two consecutive MPEG audio frames.",
            "Error opening input: Invalid data found when processing input",
            "pipe:0: Invalid data found when processing input",
            "Error opening input files: Invalid data found when processing input",
        ) or re.fullmatch(r"Invalid frame size \(\d+\): Could not seek to \d+\.", line):
            input_rejection = True
        elif line != "Error opening input file pipe:0.":
            input_rejection = False
            break
    message = f"FFmpeg {codec} finalization failed with exit code {returncode}: {error}"
    if returncode > 0 and input_rejection:
        return SegmentRemuxError(message)
    return SegmentFinalizeError(message)


class Mp3SegmentFinalizer:
    """Remux MP3 bytes without transcoding to rebuild seek metadata."""

    def __init__(
        self,
        *,
        ffmpeg_binary: str = "ffmpeg",
        timeout_seconds: float | None = None,
    ) -> None:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        self._ffmpeg_binary = ffmpeg_binary
        self._timeout_seconds = timeout_seconds

    def finalize(self, data: bytes) -> bytes:
        """Remux MP3 through FFmpeg stream-copy and emit a fresh Xing header."""

        # FFmpeg is invoked directly without a shell.
        import subprocess  # nosec B404

        if not data:
            raise ValueError("data must not be empty")

        command = [
            self._ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-write_xing",
            "1",
            "-f",
            "mp3",
            "pipe:1",
        ]

        try:
            # Fixed argv list; subprocess uses shell=False.
            completed = subprocess.run(  # nosec B603
                command,
                input=data,
                capture_output=True,
                check=False,
                timeout=self._timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise SegmentFinalizeError(f"FFmpeg binary not found: {self._ffmpeg_binary}") from exc
        except subprocess.TimeoutExpired as exc:
            raise SegmentFinalizeError(
                f"FFmpeg MP3 finalization timed out after {self._timeout_seconds} seconds"
            ) from exc

        if completed.returncode != 0:
            error = completed.stderr.decode("utf-8", errors="replace").strip()
            raise _remux_failure("MP3", completed.returncode, error)

        if not completed.stdout:
            raise SegmentRemuxError("FFmpeg MP3 finalization produced no output")

        return completed.stdout

    def finalize_stream(
        self,
        *,
        chunks: Iterator[bytes],
        output_path: Path,
        timeout_seconds: float | None = None,
    ) -> None:
        """Remux MP3 chunks to disk without materializing the full segment in RAM."""

        import os
        import subprocess  # nosec B404
        import tempfile
        import threading
        from contextlib import suppress

        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        effective_timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )

        iterator = iter(chunks)

        first_chunk: bytes | None = None
        for chunk in iterator:
            if chunk:
                first_chunk = chunk
                break

        if first_chunk is None:
            raise ValueError("chunks must contain encoded data")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        command = [
            self._ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-write_xing",
            "1",
            "-f",
            "mp3",
            "pipe:1",
        ]

        temp_path: Path | None = None
        process: subprocess.Popen[bytes] | None = None
        replaced = False

        feeder: threading.Thread | None = None
        stderr_reader: threading.Thread | None = None

        feeder_errors: list[BaseException] = []
        stderr_errors: list[BaseException] = []
        stderr_tail = bytearray()
        stderr_tail_limit = 64 * 1024

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as output_handle:
                temp_path = Path(output_handle.name)

                try:
                    process = subprocess.Popen(  # nosec B603
                        command,
                        stdin=subprocess.PIPE,
                        stdout=output_handle,
                        stderr=subprocess.PIPE,
                        bufsize=0,
                    )
                except FileNotFoundError as exc:
                    raise SegmentFinalizeError(
                        f"FFmpeg binary not found: {self._ffmpeg_binary}"
                    ) from exc

                if process.stdin is None:
                    raise SegmentFinalizeError("FFmpeg MP3 finalization did not provide stdin")
                if process.stderr is None:
                    raise SegmentFinalizeError("FFmpeg MP3 finalization did not provide stderr")

                stdin_handle = process.stdin
                stderr_handle = process.stderr

                def drain_stderr() -> None:
                    try:
                        while True:
                            data = stderr_handle.read(8192)
                            if not data:
                                break

                            stderr_tail.extend(data)

                            if len(stderr_tail) > stderr_tail_limit:
                                del stderr_tail[:-stderr_tail_limit]
                    except BaseException as exc:
                        stderr_errors.append(exc)
                    finally:
                        with suppress(OSError):
                            stderr_handle.close()

                stderr_reader = threading.Thread(
                    target=drain_stderr,
                    name="brynse-mp3-ffmpeg-stderr",
                    daemon=True,
                )
                stderr_reader.start()

                def feed_stdin() -> None:
                    try:
                        stdin_handle.write(first_chunk)

                        for chunk in iterator:
                            if chunk:
                                stdin_handle.write(chunk)
                    except BrokenPipeError:
                        # FFmpeg may close stdin early when it detects invalid input.
                        pass
                    except BaseException as exc:
                        feeder_errors.append(exc)
                    finally:
                        with suppress(BrokenPipeError, OSError):
                            stdin_handle.close()

                feeder = threading.Thread(
                    target=feed_stdin,
                    name="brynse-mp3-ffmpeg-stdin",
                    daemon=True,
                )
                feeder.start()

                try:
                    returncode = process.wait(
                        timeout=effective_timeout_seconds,
                    )
                except subprocess.TimeoutExpired as exc:
                    with suppress(OSError):
                        process.terminate()

                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        with suppress(OSError):
                            process.kill()
                        process.wait()

                    feeder.join(timeout=1)
                    stderr_reader.join(timeout=1)

                    raise SegmentFinalizeError("FFmpeg MP3 finalization timed out") from exc

                feeder.join(timeout=1)
                stderr_reader.join(timeout=1)

                if feeder.is_alive():
                    raise SegmentFinalizeError("FFmpeg MP3 stdin feeder did not terminate")

                if stderr_reader.is_alive():
                    raise SegmentFinalizeError("FFmpeg MP3 stderr reader did not terminate")

                if feeder_errors:
                    raise SegmentFinalizeError(
                        "FFmpeg MP3 stdin feeding failed"
                    ) from feeder_errors[0]

                if stderr_errors:
                    raise SegmentFinalizeError(
                        "FFmpeg MP3 stderr draining failed"
                    ) from stderr_errors[0]

                output_handle.flush()
                os.fsync(output_handle.fileno())

            if returncode != 0:
                error = (
                    bytes(stderr_tail)
                    .decode(
                        "utf-8",
                        errors="replace",
                    )
                    .strip()
                )
                raise _remux_failure("MP3", returncode, error)

            if temp_path is None or temp_path.stat().st_size == 0:
                raise SegmentRemuxError("FFmpeg MP3 finalization produced no output")

            os.replace(temp_path, output_path)
            replaced = True

        finally:
            if process is not None and process.poll() is None:
                with suppress(OSError):
                    if process.stdin is not None:
                        process.stdin.close()

                with suppress(OSError):
                    process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        process.kill()
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=5)

            if feeder is not None and feeder.is_alive():
                feeder.join(timeout=1)

            if stderr_reader is not None and stderr_reader.is_alive():
                stderr_reader.join(timeout=1)

            if temp_path is not None and not replaced:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)


class AacSegmentFinalizer:
    """Remux AAC/ADTS bytes to M4A without transcoding."""

    def __init__(
        self,
        *,
        ffmpeg_binary: str = "ffmpeg",
        timeout_seconds: float | None = None,
    ) -> None:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        self._ffmpeg_binary = ffmpeg_binary
        self._timeout_seconds = timeout_seconds

    def finalize(self, data: bytes) -> bytes:
        """Remux raw ADTS AAC into an M4A/MP4 container using stream-copy."""

        # FFmpeg is invoked directly without a shell.
        import subprocess  # nosec B404

        if not data:
            raise ValueError("data must not be empty")

        command = [
            self._ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "aac",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
            "-f",
            "mp4",
            "-movflags",
            "frag_keyframe+empty_moov",
            "pipe:1",
        ]

        try:
            # Fixed argv list; subprocess uses shell=False.
            completed = subprocess.run(  # nosec B603
                command,
                input=data,
                capture_output=True,
                check=False,
                timeout=self._timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise SegmentFinalizeError(f"FFmpeg binary not found: {self._ffmpeg_binary}") from exc
        except subprocess.TimeoutExpired as exc:
            raise SegmentFinalizeError(
                f"FFmpeg AAC finalization timed out after {self._timeout_seconds} seconds"
            ) from exc

        if completed.returncode != 0:
            error = completed.stderr.decode("utf-8", errors="replace").strip()
            raise _remux_failure("AAC", completed.returncode, error)

        if not completed.stdout:
            raise SegmentRemuxError("FFmpeg AAC finalization produced no output")

        return completed.stdout

    def finalize_stream(
        self,
        *,
        chunks: Iterator[bytes],
        output_path: Path,
        timeout_seconds: float | None = None,
    ) -> None:
        """Remux AAC chunks to M4A without materializing the segment in RAM."""

        import os
        import subprocess  # nosec B404
        import tempfile
        import threading
        from contextlib import suppress

        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        effective_timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )

        iterator = iter(chunks)

        first_chunk: bytes | None = None
        for chunk in iterator:
            if chunk:
                first_chunk = chunk
                break

        if first_chunk is None:
            raise ValueError("chunks must contain encoded data")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_fd, temp_name = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        )
        os.close(temp_fd)
        temp_path = Path(temp_name)

        process: subprocess.Popen[bytes] | None = None
        replaced = False

        feeder: threading.Thread | None = None
        stderr_reader: threading.Thread | None = None

        feeder_errors: list[BaseException] = []
        stderr_errors: list[BaseException] = []
        stderr_tail = bytearray()
        stderr_tail_limit = 64 * 1024

        command = [
            self._ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "aac",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(temp_path),
        ]

        try:
            try:
                process = subprocess.Popen(  # nosec B603
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
            except FileNotFoundError as exc:
                raise SegmentFinalizeError(
                    f"FFmpeg binary not found: {self._ffmpeg_binary}"
                ) from exc

            if process.stdin is None:
                raise SegmentFinalizeError("FFmpeg AAC finalization did not provide stdin")
            if process.stderr is None:
                raise SegmentFinalizeError("FFmpeg AAC finalization did not provide stderr")

            stdin_handle = process.stdin
            stderr_handle = process.stderr

            def drain_stderr() -> None:
                try:
                    while True:
                        data = stderr_handle.read(8192)
                        if not data:
                            break

                        stderr_tail.extend(data)

                        if len(stderr_tail) > stderr_tail_limit:
                            del stderr_tail[:-stderr_tail_limit]
                except BaseException as exc:
                    stderr_errors.append(exc)
                finally:
                    with suppress(OSError):
                        stderr_handle.close()

            stderr_reader = threading.Thread(
                target=drain_stderr,
                name="brynse-aac-ffmpeg-stderr",
                daemon=True,
            )
            stderr_reader.start()

            def feed_stdin() -> None:
                try:
                    stdin_handle.write(first_chunk)

                    for chunk in iterator:
                        if chunk:
                            stdin_handle.write(chunk)
                except BrokenPipeError:
                    # FFmpeg may stop consuming invalid encoded input early.
                    pass
                except BaseException as exc:
                    feeder_errors.append(exc)
                finally:
                    with suppress(BrokenPipeError, OSError):
                        stdin_handle.close()

            feeder = threading.Thread(
                target=feed_stdin,
                name="brynse-aac-ffmpeg-stdin",
                daemon=True,
            )
            feeder.start()

            try:
                returncode = process.wait(
                    timeout=effective_timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                with suppress(OSError):
                    process.terminate()

                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        process.kill()
                    process.wait()

                feeder.join(timeout=1)
                stderr_reader.join(timeout=1)

                raise SegmentFinalizeError("FFmpeg AAC finalization timed out") from exc

            feeder.join(timeout=1)
            stderr_reader.join(timeout=1)

            if feeder.is_alive():
                raise SegmentFinalizeError("FFmpeg AAC stdin feeder did not terminate")

            if stderr_reader.is_alive():
                raise SegmentFinalizeError("FFmpeg AAC stderr reader did not terminate")

            if feeder_errors:
                raise SegmentFinalizeError("FFmpeg AAC stdin feeding failed") from feeder_errors[0]

            if stderr_errors:
                raise SegmentFinalizeError("FFmpeg AAC stderr draining failed") from stderr_errors[
                    0
                ]

            if returncode != 0:
                error = (
                    bytes(stderr_tail)
                    .decode(
                        "utf-8",
                        errors="replace",
                    )
                    .strip()
                )
                raise _remux_failure("AAC", returncode, error)

            if temp_path.stat().st_size == 0:
                raise SegmentRemuxError("FFmpeg AAC finalization produced no output")

            with temp_path.open("r+b", buffering=0) as finalized_handle:
                os.fsync(finalized_handle.fileno())

            os.replace(temp_path, output_path)
            replaced = True

        finally:
            if process is not None and process.poll() is None:
                with suppress(OSError):
                    if process.stdin is not None:
                        process.stdin.close()

                with suppress(OSError):
                    process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        process.kill()
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=5)

            if feeder is not None and feeder.is_alive():
                feeder.join(timeout=1)

            if stderr_reader is not None and stderr_reader.is_alive():
                stderr_reader.join(timeout=1)

            if not replaced:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)


def create_safe_segment_output_service() -> SegmentOutputService:
    """Create the default runtime segment output service."""
    return SegmentOutputService(
        min_free_output_bytes=512 * 1024 * 1024,
        output_space_factor=1.25,
        finalize_base_timeout_seconds=30.0,
        finalize_throughput_bytes_per_second=8 * 1024 * 1024,
    )


class SegmentOutputService:
    """Compose range extraction, codec finalization, and atomic persistence."""

    _MAX_CHUNK_SIZE = 4 * 1024 * 1024

    def __init__(
        self,
        *,
        mp3_finalizer: Mp3SegmentFinalizer | None = None,
        aac_finalizer: AacSegmentFinalizer | None = None,
        file_writer: SegmentFileWriter | None = None,
        max_segment_bytes: int | None = None,
        min_free_output_bytes: int | None = None,
        output_space_factor: float = 0.0,
        finalize_base_timeout_seconds: float | None = None,
        finalize_throughput_bytes_per_second: float | None = None,
    ) -> None:
        if max_segment_bytes is not None and max_segment_bytes <= 0:
            raise ValueError("max_segment_bytes must be greater than zero")
        if min_free_output_bytes is not None and min_free_output_bytes < 0:
            raise ValueError("min_free_output_bytes must not be negative")
        if output_space_factor < 0:
            raise ValueError("output_space_factor must not be negative")

        timeout_policy_values = (
            finalize_base_timeout_seconds,
            finalize_throughput_bytes_per_second,
        )
        if (timeout_policy_values[0] is None) != (timeout_policy_values[1] is None):
            raise ValueError("finalize timeout policy requires both base timeout and throughput")

        if finalize_base_timeout_seconds is not None and finalize_base_timeout_seconds <= 0:
            raise ValueError("finalize_base_timeout_seconds must be greater than zero")

        if (
            finalize_throughput_bytes_per_second is not None
            and finalize_throughput_bytes_per_second <= 0
        ):
            raise ValueError("finalize_throughput_bytes_per_second must be greater than zero")

        self._mp3_finalizer = mp3_finalizer or Mp3SegmentFinalizer()
        self._aac_finalizer = aac_finalizer or AacSegmentFinalizer()
        self._file_writer = file_writer or SegmentFileWriter()
        self._encoded_writer = EncodedSegmentWriter()
        self._max_segment_bytes = max_segment_bytes
        self._min_free_output_bytes = min_free_output_bytes
        self._output_space_factor = output_space_factor
        self._finalize_base_timeout_seconds = finalize_base_timeout_seconds
        self._finalize_throughput_bytes_per_second = finalize_throughput_bytes_per_second

    def write_segment(
        self,
        *,
        source: EncodedByteSource,
        byte_range: SegmentByteRange,
        directory: Path,
        stem: str,
        codec: str,
        chunk_size: int = 64 * 1024,
        preserve_short_unowned: bool = False,
    ) -> Path:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_size > self._MAX_CHUNK_SIZE:
            raise ValueError(
                "chunk_size exceeds maximum allowed size: "
                f"{chunk_size} > {self._MAX_CHUNK_SIZE} bytes"
            )
        if not stem or not stem.strip():
            raise ValueError("stem must not be empty")

        if stem in {".", ".."} or "/" in stem or "\\" in stem:
            raise ValueError(f"unsafe output stem: {stem!r}")

        segment_bytes = byte_range.end_offset - byte_range.start_offset
        if self._max_segment_bytes is not None and segment_bytes > self._max_segment_bytes:
            raise ValueError(
                "segment exceeds maximum allowed size: "
                f"{segment_bytes} > {self._max_segment_bytes} bytes"
            )

        if self._min_free_output_bytes is not None or self._output_space_factor > 0:
            import math
            import shutil

            directory.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(directory).free

            reserve_bytes = self._min_free_output_bytes or 0
            estimated_output_bytes = math.ceil(segment_bytes * self._output_space_factor)
            required_free_bytes = reserve_bytes + estimated_output_bytes

            if free_bytes < required_free_bytes:
                raise RuntimeError(
                    f"insufficient free disk space: {free_bytes} < {required_free_bytes} bytes"
                )

        normalized = codec.strip().lower()
        finalizer: object

        if normalized == "mp3":
            finalizer = self._mp3_finalizer
            output_codec = "mp3"
        elif normalized == "aac":
            finalizer = self._aac_finalizer
            output_codec = "m4a"
        else:
            raise ValueError(f"unsupported codec for segment output: {codec}")

        # A tiny exclusion may contain fewer than the two MP3 frames that
        # FFmpeg requires for standalone remuxing. Keep the original encoded
        # bytes as an explicitly unowned artifact, without a lossy retry.
        if preserve_short_unowned and normalized == "mp3" and segment_bytes < 4096:
            raw = self._encoded_writer.write_range(
                source=source,
                byte_range=byte_range,
            )
            return self._file_writer.write(
                directory=directory,
                stem=stem,
                codec="mp3",
                data=raw,
            )

        finalize_stream = getattr(finalizer, "finalize_stream", None)

        if callable(finalize_stream):
            import os
            import tempfile
            from contextlib import suppress

            from brynse._recoverable_publication import (
                PublicationDurabilityError,
                ensure_private_recovery_directory,
                publish_private_file,
            )

            directory.mkdir(parents=True, exist_ok=True)
            directory = directory.resolve(strict=True)
            try:
                private_dir = ensure_private_recovery_directory(directory)
            except (OSError, ValueError) as exc:
                raise SegmentFileWriteError(
                    f"output storage unavailable at {directory}: {exc}"
                ) from exc

            chunks = self._encoded_writer.iter_range(
                source=source,
                byte_range=byte_range,
                chunk_size=chunk_size,
            )

            fd, private_name = tempfile.mkstemp(
                dir=private_dir,
                prefix=".brynse-stream-",
                suffix=f".{output_codec}",
            )
            os.close(fd)
            private_path = Path(private_name)
            complete = False

            try:
                if (
                    self._finalize_base_timeout_seconds is not None
                    and self._finalize_throughput_bytes_per_second is not None
                ):
                    timeout_seconds = max(
                        self._finalize_base_timeout_seconds,
                        segment_bytes / self._finalize_throughput_bytes_per_second,
                    )
                    finalize_stream(
                        chunks=chunks,
                        output_path=private_path,
                        timeout_seconds=timeout_seconds,
                    )
                else:
                    finalize_stream(
                        chunks=chunks,
                        output_path=private_path,
                    )

                if private_path.stat().st_size == 0:
                    raise SegmentRemuxError("streaming finalization produced no output")

                try:
                    with private_path.open("rb") as completed:
                        os.fsync(completed.fileno())
                    complete = True
                    return publish_private_file(
                        temp_path=private_path,
                        directory=directory,
                        stem=stem,
                        extension=f".{output_codec}",
                    )
                except PublicationDurabilityError:
                    raise
                except OSError as exc:
                    raise SegmentFileWriteError(
                        f"failed to publish finalized segment; "
                        f"completed staging: {private_path if complete else 'not available'}; {exc}"
                    ) from exc
            finally:
                if not complete:
                    with suppress(OSError):
                        private_path.unlink(missing_ok=True)

        raw = self._encoded_writer.write_range(
            source=source,
            byte_range=byte_range,
        )
        finalized = finalizer.finalize(raw)

        return self._write_finalized(
            directory=directory,
            stem=stem,
            output_codec=output_codec,
            data=finalized,
        )

    def _write_finalized(
        self,
        *,
        directory: Path,
        stem: str,
        output_codec: str,
        data: bytes,
    ) -> Path:
        if output_codec == "m4a":
            return self._write_m4a(
                directory=directory,
                stem=stem,
                data=data,
            )

        return self._file_writer.write(
            directory=directory,
            stem=stem,
            codec=output_codec,
            data=data,
        )

    def _write_m4a(
        self,
        *,
        directory: Path,
        stem: str,
        data: bytes,
    ) -> Path:
        import os
        import tempfile
        from contextlib import suppress

        from brynse._recoverable_publication import (
            PublicationDurabilityError,
            ensure_private_recovery_directory,
            publish_private_file,
        )

        if not stem or not stem.strip():
            raise ValueError("stem must not be empty")
        if not data:
            raise ValueError("data must not be empty")

        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stem}.m4a"
        temp_path: Path | None = None
        complete = False

        try:
            directory = directory.resolve(strict=True)
            private_dir = ensure_private_recovery_directory(directory)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=private_dir,
                prefix=".brynse-m4a-",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            complete = True

            return publish_private_file(
                temp_path=temp_path,
                directory=directory,
                stem=stem,
                extension=".m4a",
            )
        except PublicationDurabilityError:
            raise
        except OSError as exc:
            if temp_path is not None and not complete:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)
            raise SegmentFileWriteError(
                f"failed to write segment file: {target}; "
                f"completed staging: {temp_path if complete else 'not available'}; {exc}"
            ) from exc
