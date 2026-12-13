# Experimental profiles

The default runner does not read any `BRYNSE_*` environment variables. Research
settings are opt-in through `brynse-radio --experimental-profile FILE` (or the
same explicit option on the radio replay module). The runner logs the active
ownership mode and the names of explicitly supplied settings. Use a trusted
local JSON file, keep it with any experimental replay capture, and do not
provide untrusted configuration files to the CLI. The programmatic equivalent
is the immutable `ExperimentalProfile` on `RippingRunConfig`.

## Ownership trial

```json
{"version": 1, "ownership": "membership", "settings": {}}
```

This selects the B2 trial; it remains disabled by default. It cannot be combined
with other experimental settings or autonomous boundaries. It improves
exclusive musical attribution in the synthetic 084 matrix but can include
unlabelled jingles and speech in tracks. Crossfades cannot assign the same
encoded bytes twice under its shared-cut policy. Real ICY acceptance is pending.

## Station material

See [station-material.md](station-material.md) for the explicit supervised
profile. Do not combine the station profile with the ownership trial.

## Archived research settings

The `legacy` ownership mode accepts the following experimental JSON keys only:

- Boolean string `"0"`/`"1"`: `BRYNSE_RECURRENCE_SHADOW`,
  `BRYNSE_MEMBERSHIP_SHADOW`, `BRYNSE_UNCERTAIN_PAD`, `BRYNSE_REFINED_PAD`,
  `BRYNSE_STATION_PAIR_PUBLICATION`, `BRYNSE_BOUNDARY_SHADOW`,
  `BRYNSE_BOUNDARY_AUTHORITY`, `BRYNSE_HARD_CUT_AUTHORITY`,
  `BRYNSE_SPECTRAL_AUTHORITY`, `BRYNSE_LONG_CUT_AUTHORITY`,
  `BRYNSE_SPECTRAL_REFINEMENT`, `BRYNSE_DISPLACED_EXCLUSION_AUTHORITY`,
  `BRYNSE_SEPARATE_CUT_EXPERIMENT`, `BRYNSE_MULTISCALE_AUTHORITY`,
  `BRYNSE_ABSTENTION_AUTHORITY`, `BRYNSE_RECURRENCE_AUTHORITY`.
- `BRYNSE_EXCLUSION_GATE`: `"pad"` or empty string (disabled).
- `BRYNSE_BOUNDARY_SETTLE`: `"42"` or empty string (disabled).
- `BRYNSE_STATION_SHADOW_DIR`, `BRYNSE_RECURRENCE_ROOT`: absolute local paths.
- `BRYNSE_RECURRENCE_STATION`: nonempty station identifier.
- `BRYNSE_RECURRENCE_DIGESTS`, `BRYNSE_RECURRENCE_APPROVED_DIGESTS`:
  comma-separated lower-case SHA-256 digests, or empty string.

These are retained research paths, not supported production guarantees.
Existing compatibility guards still apply. The external speech specialist and
its `BRYNSE_SPEECH_*` settings have been removed from the distribution path;
unknown keys, duplicate keys and invalid values are rejected. There is no
implicit fallback to environment configuration. A test-only environment
variable such as `BRYNSE_REVIEW_147` remains a private fixture selector, not a
runtime option.
