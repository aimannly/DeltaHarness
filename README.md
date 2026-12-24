# DeltaHarness (`v0.3`)

Harness coding single-lane hemat token untuk Windows, dengan gateway lokal **9Router**
(`http://localhost:20128/v1`, kompatibel OpenAI Chat Completions). Fase `v0.1`
mencakup adapter 9Router + telemetri, ledger SQLite, Action Receipts (`RCPT-XX`),
Tier 0 pre-compiler, Local Token Vault, Path Guard, Guard anggaran/loop/konteks,
CLI/TUI dengan Meter Token, dan benchmark A/B/C. Fase `v0.3` menambahkan AST Zoom
Lens (`read_zoom`), `patch_symbol`, repo map L0, dan JIT Rule Injector untuk
`AGENTS.md`/`SECURITY.md`/`AGENT_LEARNINGS.md` serta `AGENTS_CHECKPOINT.md`.

## Prasyarat

- Windows 10/11 (PowerShell atau `cmd.exe`)
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- 9Router lokal berjalan di `http://localhost:20128/v1` (hanya untuk sesi live)

## Instalasi

```powershell
uv sync
```

`uv sync` membuat `.venv` di folder proyek dan memasang entry point
`delta-harness`.

## Konfigurasi API key

API key dibaca dari environment saat request dan tidak pernah ditulis ke log,
SQLite, atau transcript. Jangan membaca/menulis file `.env`:

```powershell
$env:NINE_ROUTER_API_KEY = "<api-key-anda>"
```

Teks `<api-key-anda>` di atas hanya placeholder: ganti seluruhnya dengan API
key asli dari dashboard 9Router, tanpa tanda `<` dan `>`. `status`/`info` hanya
menampilkan `set`/`unset` beserta peringatan bila nilainya masih terlihat
seperti placeholder, dan tidak pernah mencetak nilai key.

## Menjalankan tes

```powershell
uv run pytest
```

## Menjalankan CLI/TUI

```powershell
uv run delta-harness
uv run delta-harness status
uv run delta-harness --help
```

- Default model: `models.executor` (`kenari/muse-ember-1-1`). Override dengan
  `--model` atau `--config`.
- Toolset terkunci per sesi: `read_file`, `write_file`, `replace_text`, `shell`,
  `inspect_receipt`, `rehydrate_ref`, `read_zoom`, `patch_symbol`, `ripgrep`.
- Setiap pesan pengguna membuat `task_id` di `.delta_harness/ledger.db`
  (`execution_transcript` + `tasks`).
- `--non-interactive` atau `-p/--prompt` hanya untuk query non-shell; perintah
  shell dan path terproteksi tetap ditolak bila tidak ada konfirmasi manual.
- Meter Token menampilkan pemakaian konteks vs `context_limit`, cache hit ratio,
  turn/budget tugas, dan **estimasi** biaya sesi dalam IDR (ditandai estimasi;
  tampil `tidak diketahui` bila usage/tarif tidak tersedia). Kolom
  `global_usage.db.cost_usd_est` tetap `NULL` di `v0.1`.

## Baca/tulis hemat & JIT (`v0.3`)

- **AST Zoom Lens (`read_zoom`)**: `level` `L0` (map simbol + rentang baris),
  `L1` (interface/import/docstring), `L2` (body penuh satu simbol), dan `L3`
  (raw penuh). Python memakai `ast`; JS/TS memakai scanner lokal tanpa dependency
  eksternal dengan fallback regex. Parse error dikembalikan sebagai fallback
  berisi nomor baris dan penanda area error. Hasil `read_zoom` discrub vault,
  dibatasi receipt/output guard, dan tercatat di File Ledger; `[REF:]` untuk
  pembacaan sebagian hanya dikembalikan bila rentang yang diminta sudah tercakup
  range terlihat aktif.
- **`patch_symbol`**: mengganti satu simbol dari deklarasi penuh, body-only, atau
  unified diff (Python/JS/TS). Placeholder vault hanya di-restore bila berasal
  dari file target, sintaks divalidasi sebelum file ditimpa, Path Guard dan
  konfirmasi path terproteksi tetap berlaku, dan File Ledger disinkronkan dengan
  hash baru serta visible range diinvalidasi (`in_active_context=False`).
- **Repo Map L0**: ringkasan deterministik isi workspace (export/class/signature,
  heading Markdown, key JSON) yang discrub vault, mengecualikan pola
  `watcher_ignore` dan `guard.deny_paths`, disimpan di `epoch_snapshots.repo_map_l0`, dan tampil
  sebagai `[Repo Map L0]` di frozen layer kapsul.
- **JIT Rule Injector (FR-08)**: heading `AGENTS.md`, `SECURITY.md`, dan
  `AGENT_LEARNINGS.md` diparsing menjadi rule card bertag (`globs`, `keywords`,
  `risk_level`; metadata HTML `<!-- jit: ... -->` atau baris `key: value`, dengan
  inferensi tag bila absen). Seleksi deterministik dibatasi `jit_rules.top_k`
  (fallback `memory.learnings_jit_top_k`), kartu `always_on` didukung lewat
  `jit_rules.default_always_on`. Kartu disuntik sebagai role `system_jit` di ujung
  Blok 3, dipertahankan sampai Epoch Flush berikutnya, lalu disuntik ulang bila
  pemicunya masih aktif.
- **`AGENTS_CHECKPOINT.md`**: dimuat terbatas (~600 token / ~60 baris) hanya pada
  Blok 2 (Epoch Snapshot) Turn 1 sesi baru dan otomatis dilepas setelah Epoch
  Flush pertama.

## Benchmark A/B/C

```powershell
uv run python benchmarks/bench_ab.py --mock
```

`--mock` memakai fixture sintetis tanpa jaringan. Untuk run live ke 9Router:

```powershell
$env:NINE_ROUTER_API_KEY = "<api-key-anda>"
uv run python benchmarks/bench_ab.py --output-dir benchmarks/results
```

Laporan JSON + CSV memuat `run_id`, `scenario`, `variant`, `gateway_version`,
koreksi buffer `2000`, `completion_tokens`, `cached_tokens`,
`prompt_cache_hit_ratio`, Tier 0 compression yield, `rehydration_count`,
`task_pass_rate`, serta biaya efektif `E` pada rasio terverifikasi
(`95/3250 ≈ 0.029` DeepSeek, `50/1500 ≈ 0.033` Muse) dan rasio acuan `0.1`/`0.25`.

## Benchmark Perbandingan 3-Harness (Task 11 / Gate v0.1)

```powershell
uv run python benchmarks/bench_compare.py --mock
```

Benchmark default menjalankan matriks **10 run × 3 skenario × 3 harness = 90 run**:
Skenario A (bug fix satu file), B (refactor lintas file 3–5 file), dan C
(debugging log kegagalan >500 baris) pada DeltaHarness, OpenCode `2.6.4` polos
(`@opencode/cli@2.6.4`), serta OpenCode `2.6.4` + plugin
`@tarquinen/opencode-dcp@3.2.2`. Setiap run live mendapat repo fixture terisolasi,
menjalankan harness nyata ke 9Router, lalu mengeksekusi suite `pytest` asli repo
tersebut untuk menentukan `task_pass_rate` (`pass_rate_source=real_pytest`).

`--mock` adalah smoke test offline: menerapkan solusi referensi fixture dan tetap
menjalankan `pytest` asli, tetapi tidak memanggil harness live/9Router dan tidak
mengunduh toolchain. Telemetri biaya mock bersifat sintetis; laporannya selalu
`gate_valid=false` dan `gate_status=mock_not_gate` (bukan Gate).

Untuk run live (butuh 9Router di `http://localhost:20128/v1` dan API key):

```powershell
$env:NINE_ROUTER_API_KEY = "<api-key-anda>"
uv run python benchmarks/bench_compare.py --output-dir benchmarks/results
```

OpenCode `2.6.4` dan DCP `3.2.2` di-provision sekali secara terisolasi lewat npm
ke direktori toolchain (default `%TEMP%\delta_harness_bench_tools`, bisa diubah
dengan `--tools-dir`); versi yang berbeda ditolak. Opsi lain: `--runs`,
`--scenario`, `--harness`, `--timeout-sec`, `--config`, `--model`, `--output-dir`,
dan `--keep-workspaces`. Timeout per run harness default **600 detik** dan sama
untuk ketiga harness. Run dengan `harness_timed_out=true` selalu dihitung
`task_passed=false` meskipun pytest kebetulan lulus setelah perubahan parsial;
jumlahnya dilaporkan di `timeout_summary`, agregat `harness_timed_out_runs`, dan
baris `timeouts:` pada tabel.

Dengan `--keep-workspaces`, setiap run menyimpan salinan workspace, stdout/stderr
harness yang sudah discrub (`harness_stdout.txt`, `harness_stderr.txt`), dan
`ledger_export.json` untuk DeltaHarness di
`<output-dir>/<run-id>/runs/<scenario>-<harness>-run<N>/`; path artefak juga
dicatat pada baris laporan. Tanpa flag ini workspace sementara tetap dihapus.
Sebelum grading pytest, file test dan konfigurasi pytest fixture dipulihkan ke
versi asli dan file test tambahan dihapus; perubahan agent dicatat pada field
`fixture_tampered`/`fixture_tamper_details` dan ringkasan `fixture_integrity`.
Dengan `--keep-workspaces`, salinan file yang diubah/ditambah agent di area
fixture disimpan ke `<run-dir>/tampered/` (path relatif dipertahankan) sebelum
dipulihkan/dihapus agar bisa diaudit.

Gate v0.1 hanya sah untuk matriks live lengkap 10×3×3 dengan semua baris
mengeksekusi pytest asli. Kriteria: penurunan biaya input efektif `E` Skenario C
DeltaHarness vs OpenCode polos minimal **30%** pada rasio terverifikasi dan kedua
rasio acuan (`0.1`/`0.25`), jumlah kegagalan task DeltaHarness maksimal 1 lebih
banyak dari OpenCode polos per 30 run, serta hasil OpenCode + DCP wajib dilaporkan
(`opencode_dcp_comparison`). Laporan JSON + CSV memuat `gate_valid`,
`gate_passed`, `gate_blockers`, agregat per harness/skenario/sel, dan field biaya
efektif `E` tiap run.

Setiap run OpenCode + DCP mendapat `.opencode/dcp.jsonc` (`enabled=true`,
`debug=true`, `autoUpdate=false`) agar log inisialisasi/pruning tersedia tanpa
update jaringan. Run DCP dianggap gagal bila log tidak memuat penanda
`DCP initialized` atau `DCP V2 initialized`; field baris `dcp_plugin_loaded`,
`dcp_pruned`, dan `dcp_prune_tokens_est` (plus `dcp_summary` dan agregat) melaporkan
bukti load serta apakah pruning terjadi dari log/session state DCP. Gate
`gate_valid=false` bila bukti load DCP hilang atau status pruning tidak diketahui.

Urutan eksekusi live diinterleave per run: `skenario -> run_index -> harness`
dengan rotasi `(run_index - 1 + scenario_index) % 3`, sehingga semua harness
menyelesaikan run yang sama sebelum run berikutnya. Setiap run memakai repo
fixture baru dan home sibling `.<nama-workspace>-opencode-home` untuk
`XDG_CONFIG_HOME`/`XDG_DATA_HOME`/`XDG_CACHE_HOME`/`XDG_STATE_HOME` terisolasi;
hanya kode toolchain pinned di `node_modules` yang dipakai bersama. Dengan begitu
cache lokal/session/log/session state tidak terbawa antar-run, sementara rotasi
urutan menyeimbangkan efek cache sisi provider akibat posisi eksekusi.

Smoke test live Windows untuk 1 run/sel (3 skenario × 3 harness = 9 run; bukan
Gate karena `runs_per_cell=1`, jadi exit code 1 memang diharapkan):

```powershell
$env:NINE_ROUTER_API_KEY = "<api-key-anda>"
uv run python benchmarks/bench_compare.py --runs 1 --run-id live-smoke `
  --output-dir benchmarks/results/smoke
$r = Get-Content benchmarks/results/smoke/compare_live-smoke.json -Raw |
  ConvertFrom-Json
"rows=$($r.results.Count) mode=$($r.mode) gate_valid=$($r.gate_valid) " +
  "dcp_loaded=$($r.dcp_summary.plugin_loaded_runs)/$($r.dcp_summary.runs)"
$r.results | Group-Object harness, scenario |
  ForEach-Object { "{0}: {1}" -f $_.Name, $_.Count }
```

Pastikan 9Router hidup di `http://localhost:20128/v1`; provisioning OpenCode
`2.6.4` + DCP `3.2.2` pertama kali butuh npm/akses jaringan ke direktori toolchain
(default `%TEMP%\delta_harness_bench_tools`, atau `--tools-dir`).

## Keamanan (penting)

- **Sandbox OS belum ada di `v0.1`.** Setiap perintah `shell` wajib menampilkan
  perintah utuh dan meminta **konfirmasi manual** pengguna sebelum dijalankan;
  selain `y`/`yes` (termasuk EOF / non-interaktif) dianggap ditolak.
- Environment subprocess dibersihkan: `NINE_ROUTER_API_KEY` dan variabel sensitif
  lain tidak diwariskan; `PYTHONUTF8=1` dipaksa.
- `harness.config.json` dan `.delta_harness/**` tidak pernah bisa ditulis tool.
  Path terproteksi (`AGENTS.md`, `SECURITY.md`, `.git/**`, file CI,
  `package.json`, `pyproject.toml`, dll.) butuh konfirmasi manual.
- Secret diganti placeholder `[SEC_XX]` oleh Local Token Vault sebelum dikirim ke
  model atau disimpan ke SQLite. Placeholder hanya boleh di-restore saat menulis
  balik ke file asal; argumen shell dan HTTP tidak pernah menerima placeholder.
- `PRD.md` bersifat frozen; jangan diubah tanpa izin pemilik.

## Struktur singkat

| Path | Isi |
| --- | --- |
| `src/delta_harness/router.py` | Adapter 9Router, normalisasi usage, telemetri FR-05 |
| `src/delta_harness/ledger/` | Skema + helper SQLite (`ledger.db`, `global_usage.db`) |
| `src/delta_harness/compiler/` | Local Token Vault + Tier 0 pre-compiler + `repo_map` L0 + `jit_rules` |
| `src/delta_harness/tools/` | `path_guard`, `receipts`, `files`, `shell`, `schemas`, `ast_zoom`, `read_zoom`, `patch_symbol` |
| `src/delta_harness/guard.py` | FR-11: budget, loop guard, pagar konteks |
| `src/delta_harness/cli.py` | CLI/TUI single-lane + Meter Token |
| `benchmarks/bench_ab.py` | Benchmark A/B/C (mock & live) |
| `benchmarks/bench_compare.py` | Benchmark 3-harness × 3 skenario (mock & live, Gate v0.1) |
| `benchmarks/compare_*.py` | Fixture + pytest asli, adapter/provisioning OpenCode 2.6.4/DCP 3.2.2, agregasi & Gate |
