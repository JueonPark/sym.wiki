# Issue 302 — archived first edition

[Current English edition](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Issue #302](https://github.com/JueonPark/sym/issues/302) · [Catalog](https://github.com/JueonPark/sym/wiki/Artifacts)

The English edition supersedes the initial publication. Both versions use the same 87 JSONL measurement files, 103 original CSV files and 11 public event databases. The first edition remains immutable for checksum verification. Its report and explorer use the original publication language. The current edition adds an English optimization analysis and a separate paired comparison derived from saved data.

## Immutable package

| Field | Value |
| --- | --- |
| Identifier | `qwen-serving-issue302-2026-12-14-v1` |
| Measured Sym checkout | [8811b1583ad9ac1dbbeb374a819bf32f129673c3](https://github.com/JueonPark/sym/tree/8811b1583ad9ac1dbbeb374a819bf32f129673c3) |
| Runtime and compiler base | [274e4d91e467abae04e2c0c97cc0de569965a6cc](https://github.com/JueonPark/sym/tree/274e4d91e467abae04e2c0c97cc0de569965a6cc) |
| Archive | `sym-issue302-2026-12-14-v1.tar.gz` · 58,335,873 bytes · [part 1](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/sym-issue302-2026-12-14-v1.tar.gz.part-001) and [part 2](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/sym-issue302-2026-12-14-v1.tar.gz.part-002) |
| SHA-256 | `7f2cd68e900bd0db7d39dd2f08bf8308641f148f995e31d6bd0cc1291424ea1e` |

[Download manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/manifest.json) · [Checksums for parts, archive and quick downloads](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/SHA256SUMS) · [Offline explorer ZIP](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/explore.zip)

The archive contains 344 checksummed files plus the inventory. The full report, 87 JSONL files, 103 CSV files, measurement drivers, prototype patch and HTML explorer retain their original bytes. Twelve logs have local paths normalized. Eleven fresh SQLite databases contain the CUDA and NVTX columns used for analysis. Raw Nsight captures and unrestricted exports contain process environment and device metadata and remain private. See `PUBLICATION.md` and `trace_export.py` for the exact scope. For a quick comparison, unzip the explorer and open `explore.html` locally. It contains 63 experiments and 266 policy entries.

## Anonymous download and CPU replay

Run in an empty directory with Python 3.10+ and standard shell utilities. The Wiki helper checks the size and SHA-256 of each part and the assembled archive. The first verification reprocesses all 11 event databases. The final verification checks the regenerated outputs against the file inventory.

```sh
set -eu
curl -fsSL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
printf '%s  %s\n' f8475b9b97513a113037a95a9d508787e74302c93a23fb9489ad735f4c7aabe2 fetch_artifact.py | sha256sum -c -
python3 -B -S fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/manifest.json --output .
printf '%s  %s\n' 7f2cd68e900bd0db7d39dd2f08bf8308641f148f995e31d6bd0cc1291424ea1e sym-issue302-2026-12-14-v1.tar.gz | sha256sum -c -
tar -xzf sym-issue302-2026-12-14-v1.tar.gz
cd qwen-serving
sha256sum -c SHA256SUMS
python3 -X utf8 -B -S verify.py --traces
python3 -X utf8 -B -S summarize.py
python3 -X utf8 -B -S traffic_analysis.py $(cat traffic-cases.txt)
python3 -X utf8 -B -S effects.py
python3 -X utf8 -B -S appendix.py
python3 -X utf8 -B -S explore.py
python3 -X utf8 -B -S verify.py
```

## Publication verification

On 2026-12-14 an anonymous download of both pieces reproduced the archive hash. CPU replay with Python 3.10.12 checked all 11 event databases and 448 values in the report tables. All 344 file hashes matched before and after regenerating the summaries, tables and interactive explorer. The 87 JSONL files and 103 CSV files also matched the original study byte for byte. This check used saved measurements.

[Machine-readable publication verification](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/verification.json)
