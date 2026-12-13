# Brynse 0.1.5 — 2026-12-13

The existing 0.1.4 tag (2026-11-16) is superseded; it contained the
attribution defect diagnosed in the independent audit. That tag is preserved.

## Scope

0.1.5 is primarily a conservation, recovery and reliability release. The default
radio ownership policy remains the conventional router. On the tested 084 and
historical cases, default attribution did not improve relative to the
`d08b258` preintegration baseline. This is not a claim of improved default
song separation compared with 0.1.3.

## Changes

- Durable F-2 publication receipts and terminal coverage records; raw recovery
  for audio that cannot safely be finalized as a standalone media artifact.
- Short titled and untitled MP3 ranges are recovered structurally rather than
  relying on FFmpeg diagnostics. Recoverable positive remux exits preserve the
  source range. Operational failures retain recoverable spool data.
- The isolated B1 candidate passed the public suite with FFmpeg 5.1, 6.1,
  7.1 and 9.x (1,576 passing tests per version). The later 176 candidate passed
  the complete native public/private suites and two equivalence replays. The
  audited merged source passed [Brynse CI](https://github.com/pitill0/brynse/actions/runs/49135591852)
  and the [permanent FFmpeg matrix](https://github.com/pitill0/brynse/actions/runs/49135591888)
  on GitHub (commit `45812c5`). The version-only release revision must also
  pass both workflows before tagging; its run links will be recorded in the
  published release notes.
- Experimental behavior is explicit, validated and logged. Ambient research
  environment settings do not activate the default runner; external speech
  executable selection was removed from the distribution path.

## Optional experimental ownership

Use a trusted local profile containing:

```json
{"version": 1, "ownership": "membership", "settings": {}}
```

Pass `--experimental-profile FILE` to `brynse-radio`. This is opt-in and cannot
be combined with other research settings. In the 084 controlled matrix (six
programs, five synthetic ICY offsets, 180 nonterminal song evaluations per
profile), missing music decreased from 1,259.31 s to 93.24 s; music in `unowned`
from 1,110.58 s to zero; foreign music from 157.27 s to 89.73 s. Nonmusical
contamination increased from 220.05 s to 261.85 s and one raw per-song missing
regression was reported in a crossfade. Exclusive-region metrics are a
complement, not a replacement for the original gate. No claim is made of
perfect assignment or independent real-world generalization. B2 trial remains
`REVIEW_REQUIRED`; the default policy is unchanged. The 177 proposal was not
integrated after three equivalent no-gain pilots.

## Known limitations

- Default attribution can assign song material to `unowned` or the wrong
  track; the 11.64 s B169-02 example remains an unresolved listening review.
- The experimental ownership policy may attribute jingles/speech to songs.
  Crossfades cannot assign the same encoded packet to two tracks without
  violating exclusive conservation. Terminal incomplete material stays raw.
- G7-S supervised station material is experimental (two captures, synthetic
  ICY offsets, fixed thresholds, limited music references); it is not an
  independent general-purpose jingle classifier. ICY latency fusion is inactive.
- Continuous decoded PCM identity is not certified. Encoded packet equivalence
  and exact recovery-byte conservation are different claims.
- No autonomous Streamripper comparison or real-world attribution benchmark
  has been certified. FFmpeg is a metadata-driven stream-copy reference only.
- Real-stream acceptance: two simultaneous sessions of approximately one hour,
  MP3 and AAC, with default configuration and FFmpeg 9.1. Both passed ledger
  and packet/raw recovery conservation, requested stop and memory checks.
  14/15 receipts and 19/17 metadata changes were recorded respectively.
  This reduced soak was accepted by the independent auditor for this release.
  A six-hour soak remains planned before 0.1.6.
- Independent audit 196 accepted the conservation scope and the experimental
  limitations. Publication remains conditional on version-only changes, green
  GitHub CI and an annotated tag from main. The Gitea FFmpeg job is affected
  by runner infrastructure limitations; GitHub is the authoritative matrix.
