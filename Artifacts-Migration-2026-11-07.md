# Artifact migration verification — 2026-11-07

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts)

All four historical experiment packages are publicly downloadable from this Wiki.
The original archives are unchanged: 668,103,354 bytes in 23 pieces, each at most
32 MiB. This verification concerns preservation and reproduction of saved data;
it does not introduce new GPU measurements or change the scientific conclusions.

## Public download and reproduction

The published helper and every package were downloaded without authentication into
a fresh directory. Each piece and complete archive matched its SHA-256, and every
file in each original inventory passed both size and SHA-256 checks.

| Artifact | Original files verified |
| --- | ---: |
| `experiments-2026-11-04-v1` | 17,264 |
| `profile-issue263-2026-11-07-v1` | 18,400 |
| `prepared-groups-issue264-2026-11-07-v1` | 13,442 |
| `automatic-prepared-issue265-2026-11-07-v1` | 3,273 |

All **52,379** inventory entries passed. The original E1–E5 manifest checker
also passed. Python 3.14.7 reproduced all six saved analysis JSON objects exactly:

- #263: campaign summary, including correlated trace analysis.
- #264: grouped ablation and acceptance campaigns.
- #265: selection, E3 lifecycle and held-out campaigns.

The verified Wiki payload commit is `950303c4613c40047ef2f637dc31f0dfcd073503`. The receipt records
the `artifacts/` and `scripts/` Git tree hashes so subsequent documentation changes
can be distinguished from changes to verified data or the downloader.

[Public-download and reanalysis receipt](https://raw.githubusercontent.com/wiki/JueonPark/sym/verification/2026-11-07-public-download.json)

## Migration checks

Seven downloader tests passed, covering reconstruction, corrupt/truncated data,
existing-file preservation, path validation and the complete archive checksum.
Five retirement-gate tests passed, covering fresh verification runs, publication
revision checks and complete reference scanning. An independent review identified
two important verification-gate issues; both were corrected and tested before
reference updates or release deletion.

Migration is complete. Fourteen issue bodies, three PR bodies and three related
comments now point to Wiki artifacts. A fresh scan of all issue/PR bodies, issue
comments, inline review comments and review summaries found no remaining links to
the four retired artifact releases. Updated records retained their issue/PR states.
All new destinations were available before retirement.

The `experiments-2026-11-04-v1` Release was deleted after verification. The three
software releases `v0.0.1`, `v0.1.0` and `v0.1.1` remain unchanged, and the source
Git tags remain available. The other three artifact releases had already been
retired; their complete backed-up packages are now included in this Wiki.

[Reference scan](https://raw.githubusercontent.com/wiki/JueonPark/sym/verification/2026-11-07-reference-rescan.json) · [Destination checks](https://raw.githubusercontent.com/wiki/JueonPark/sym/verification/2026-11-07-destinations-verified.json) · [Release retirement](https://raw.githubusercontent.com/wiki/JueonPark/sym/verification/2026-11-07-retirement-verification.json)

Maintained source documentation is updated in [PR #278](https://github.com/JueonPark/sym/pull/278).
Historical documents inside archives retain their original bytes, including old
hosting instructions; the current Wiki pages supersede those instructions.
