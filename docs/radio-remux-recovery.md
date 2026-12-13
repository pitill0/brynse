# Radio remux recovery

## Scope

The radio session output writer may recover encoded audio when FFmpeg
returns a positive exit status or produces an empty successful output.
Eligibility for recovery is independent of stderr text and FFmpeg version.
An eligible failure is not proof of an input defect: recovery still requires
a successful durable write and receipt for the exact source range.

The policy does not alter acoustic boundary decisions.

## Publication contract

- Recovery artifacts contain original encoded source bytes.
- Their extension is `.bin`, not a finalized audio container extension.
- The publication ledger records the `recovery` disposition.
- Transition provenance identifies the recovered range and original label.
- Normal track and segment callbacks are suppressed for recovered outputs.
- Recovery or provenance failures must prevent spool advancement.
- Launch failures, timeouts, signal termination, source-read failures and
  storage exceptions remain fatal. A positive FFmpeg exit, even with a storage
  diagnostic, permits an attempt at raw recovery; if that write or its receipt
  fails, spool advancement is forbidden.

Existing finalized audio and terminal recovery contracts are preserved.

## Validation

The mandatory regression suite generates MP3 audio locally using FFmpeg
and exercises single-frame rejection without external music downloads.
Additional tests cover positive exit statuses independent of process diagnostics,
MP3 and AAC recovery through injected failures, source-byte equality,
and failed recovery without offset advancement.

The generic non-radio finalization API retains its existing error
propagation contract.

## Experimental corpus

The November 2026 external audit reproduced false exclusions and a
single-frame MP3 finalization failure using real recordings.

The local experimental baseline uses:

- Brynse base revision:
  `46458816fc840634f3768583f1da6ca2304d9d81`
- librosa/data revision:
  `5285c94e33c74bbe97501f5c9fa95e5e2ce55d48`
- Programmes: clean, natural and radio.
- Normal and broadcast-processed variants.
- ICY offsets: -6, -3, 0, +3 and +6 seconds.

The recovery implementation completed all 30 scenarios during local
validation. Its recovered MP3 frame matched the original 418 source
bytes exactly. The subsequent diagnostic-classification hardening was
validated against the original failing scenario.

These results describe publication robustness, not acoustic accuracy.
The corpus still exhibits incorrect musical exclusions.

The external audit harness, source recordings, attribution information
and experimental results are maintained separately. Recordings with
license restrictions are not distributed with Brynse.

A synthetic regression remains part of the ordinary test suite.
The complete external corpus is a separate acoustic acceptance workload.

## Short unowned MP3 payloads

Unowned MP3 ranges smaller than 4096 bytes retain the existing raw-byte
preservation policy. They are published as `.bin` recovery artifacts, not
standalone MP3 files. The ledger records `recovery`, the transition receipt
records `unowned_recovered`, and the ordinary unowned media callback is not
emitted. No padding, frame duplication or transcoding is introduced. This
does not change the acoustic boundary or the original source-byte interval.

## Short titled MP3 payloads

An outgoing titled range matching exactly one complete frame in the mapped
MP3 timeline bypasses remuxing and is written through the raw recovery path.
The outgoing receipt records `outgoing_recovered`; the ledger records
`recovery` and the normal media callback is suppressed. Multi-frame titled
segments retain the normal finalization path. Rejection of any other mapped
range with a positive FFmpeg exit is eligible for the same durable recovery.
