# Artifact management

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts)

## Publication policy

Use this Wiki as the canonical artifact catalog and hosting location. Do not create
GitHub Releases for experiment artifacts. Keep software releases (`v0.0.1`, `v0.1.0`,
`v0.1.1` and future software versions) separate from experiment evidence.

An artifact entry must identify its source commit, input/runtime versions, exact
archive SHA-256, file inventory, environment, reproduction commands and interpretation
limits. Include negative and excluded results with their acceptance rules.

Published data is immutable. Corrections get a new artifact identifier and a page
explaining the change; never overwrite accepted data silently. Link issues and PRs
to their version page, and use the Artifacts page for cross-campaign discovery.

## Storage and downloads

The four historical packages are preserved in full, including original binaries and
caches. Archive parts under `artifacts/<identifier>/` are at most 32 MiB each;
`manifest.json` records their order, sizes and SHA-256 values plus the complete archive
hash. `scripts/fetch_artifact.py` verifies and reassembles one package without extracting
or overwriting different existing files. It requires Python 3.10+ only.

For future evidence, avoid duplicating unchanged large runtimes/caches when a pinned,
verified dependency supplies the same bytes. State all required dependencies explicitly.
Keep the Wiki below GitHub's file-count and Git object-size limits. Files can be edited
locally by cloning `https://github.com/JueonPark/sym.wiki.git` and pushing the default
branch. Do not alter a user's concurrent Wiki edit; fetch and reconcile before pushing.

## Verification before retiring an old location

1. Verify each source archive against its recorded checksum.
2. Check that every part is <=32 MiB and reconstruction has the original archive hash.
3. Publish, then download without authentication using the documented commands.
4. Verify every extracted original file and rerun saved-data analysis where supported.
5. Update previous issue/PR descriptions and artifact-related comments to the Wiki.
6. Retire the old artifact location only after these checks pass. Preserve source Git tags.

Old guides inside immutable archives may contain historical Release URLs or access
instructions. The current Wiki version page supersedes their hosting instructions;
original content stays unchanged for provenance. Migration verification records are
linked from the catalog once complete.
