# Experimental station-material publication

Station-pair publication is opt-in. It requires operator-reviewed references for
one station item and one protected music excerpt per exact stream URL. A match
is not independent proof of semantic identity. Do not enroll unreviewed audio.

Prepare a local 16 kHz mono signed 16-bit PCM WAV. Select non-overlapping
reviewed intervals, each 1–30 seconds long. Example (replace URL, intervals,
and paths with your own reviewed material):

```sh
python -m brynse.integrations.radio.station_provision \
  --root "$HOME/.local/share/brynse/stations" \
  --url 'https://example.invalid/radio' --wav reviewed.wav \
  --station 30 45 --music 5 15 --provenance 'operator review' --reviewed
```

The URL must match the runner URL exactly. Existing enrollment is not
replaced. Keep reference files private and back up the directory.
To activate publication, create an explicit JSON profile, for example
`station.json` (replace the absolute path):

```json
{
  "version": 1,
  "ownership": "legacy",
  "settings": {
    "BRYNSE_STATION_SHADOW_DIR": "/home/operator/.local/share/brynse/stations",
    "BRYNSE_BOUNDARY_SHADOW": "1",
    "BRYNSE_BOUNDARY_SETTLE": "42",
    "BRYNSE_STATION_PAIR_PUBLICATION": "1"
  }
}
```

```sh
brynse-radio 'https://example.invalid/radio' --output tracks \
  --experimental-profile station.json --no-transient-exclusion
```

Without the explicit profile, station-pair publication is disabled. The
legacy `BRYNSE_*` names above are JSON keys, not environment variables.

Use semantic mode only, without autonomous boundaries, exclusion padding or
legacy uncertain padding. An incompatible configuration is rejected. Pair
publication may delay ordinary titles by up to the configured hold window
(30 seconds in the current runner), and requires subsequent acoustic context.
Unknown or conflicting material does not authorize a joint exclusion. The
existing F2 unowned publication/recovery contract preserves encoded material.
The remux contract does not guarantee bit-identical independently decoded PCM
at compressed-frame boundaries. The lossless writer and ICY latency activation
are not implemented/enabled, respectively. Enrollment is not autonomous.

## Private historical acceptance

The historical WAVs are not distributed in Git or packages. Ordinary CI skips
historical-only tests when `BRYNSE_REVIEW_147` is unset. For private acceptance,
set it to the directory containing the reviewed R01.wav and R02.wav and verify
both SHA256 values against the review manifest before running pytest. A set
but invalid directory fails the tests rather than silently skipping them.
