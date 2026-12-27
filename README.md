# DeltaHarness (`v0.4.0`)

Harness coding single-lane hemat token untuk Windows, dengan gateway lokal **9Router**
(`http://localhost:20128/v1`, kompatibel OpenAI Chat Completions).

Fitur inti mencakup adapter 9Router dengan streaming/retry/fallback dan telemetri,
ledger SQLite, Action Receipts (`RCPT-XX`), Tier 0 pre-compiler, Local Token Vault
(termasuk pola TOML kustom), Path Guard, Guard anggaran/loop/konteks, kapsul konteks
3-layer dengan resume sesi, CLI/TUI dengan Meter Token, AST Zoom Lens (`read_zoom`)
multi-simbol, `patch_symbol`, `ripgrep`, repo map L0, JIT Rule Injector, laporan
usage `/usage` (FR-14), kesadaran token/budget (FR-16..20), dual-lane
Planner–Executor dengan plan approval dan eskalasi (FR-28/29), subagent eksplorasi
`/explore` (FR-13), handoff/checkpoint via `worker_free` (FR-10/26), serta
auto-learnings dengan promotion gate (FR-27), dan Delta Cockpit TUI read-only
opsional (FR-32 Tahap A, extra `tui`).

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

Untuk Delta Cockpit TUI (opsional; membutuhkan Textual):

```powershell
uv sync --extra tui
```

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
uv run pytest -q
```

Suite tes berjalan offline (tanpa 9Router/API key). Baseline saat ini:
**737 passed, 4 skipped**.

## Menjalankan CLI/TUI

```powershell
uv run delta-harness
uv run delta-harness status
uv run delta-harness info
uv run delta-harness --session S-123
uv run delta-harness --prompt "jelaskan struktur proyek" --non-interactive
uv run delta-harness export --output audit.json
uv run delta-harness tui --session S-123
uv run delta-harness --help
```

- Default model: `models.executor` (`kenari/muse-ember-1-1`). Override dengan
  `--model` atau `--config`.
- `--session`/`-s <id>` membuat sesi baru atau melanjutkan sesi yang sudah ada.
  Resume memvalidasi `pinned_prefix_hash` (model, system prompt, toolset, versi);
  mismatch menghasilkan error yang jelas, bukan crash. Riwayat pesan dan pasangan
  tool-call direkonstruksi dari ledger tanpa `insert_session` ganda.
- Toolset terkunci per sesi: `read_file`, `write_file`, `replace_text`, `shell`,
  `inspect_receipt`, `rehydrate_ref`, `read_zoom`, `patch_symbol`, `ripgrep`.
- Setiap pesan pengguna membuat `task_id` di `.delta_harness/ledger.db`
  (`execution_transcript` + `tasks`). Status task mencakup `active`, `completed`,
  `paused`, dan `cancelled` (termasuk saat `KeyboardInterrupt`/`CancelledError`).
- `--non-interactive` atau `-p/--prompt` hanya untuk query non-shell; perintah
  shell dan path terproteksi tetap ditolak bila tidak ada konfirmasi manual.
- Slash command interaktif:
  - `/context` dan `/usage [1|7|14|30]` lokal tanpa memanggil LLM.
  - `/planner [model_id]`, `/executor [model_id]`, `/swap` mengganti model per lane;
    perubahan model memicu epoch flush `model_swap` hanya pada lane yang berubah.
  - `/plan [goal]` mengaktifkan lane Planner (read-only, tool eksplorasi saja),
    menghasilkan `PLAN-XX` draft yang disimpan di `plan_artifacts`; `/build`
    menyetujui dan menjalankan lewat Executor dengan konteks hanya PLAN + file
    target (Zero Replay Tax), `/revise <feedback>` membuat versi baru, `/cancel`
    membatalkan tanpa memanggil Executor. Mode non-interaktif tidak
    auto-approve `/build`.
  - `/handoff` dan `/new` memanggil `worker_free` untuk menulis ulang
    `AGENTS_CHECKPOINT.md` (5 blok, ~600 token/~60 baris); `/new` juga merotasi
    ke sesi baru yang memuat checkpoint di Turn 1.
  - `/explore <pertanyaan>` menjalankan subagent read-only dan hanya memasukkan
    ringkasan (scrubbed) ke konteks utama sambil mencatat `agent_tasks`.
  - `/learnings [pending|view|approve <id>|reject <id>|graduate|evict]` mengelola
    rule `agent_learnings`; menampilkan `AGENT_LEARNINGS.md` butuh persetujuan
    eksplisit.
- Output streaming selalu discrub vault; token yang berpotensi menjadi bagian
  secret ditahan sampai aman, sehingga secret yang terpecah antar-chunk tidak
  bocor ke konsol.
- Meter Token menampilkan pemakaian konteks vs `context_limit`, cache hit ratio,
  turn/budget tugas, dan **estimasi** biaya sesi dalam IDR/currency model (ditandai
  estimasi; tampil `tidak diketahui` bila usage/tarif tidak tersedia).
- `export` mengekspor turn yang sudah discrub per lane, hash file, dan output
  receipt dalam JSON; `status`/`info` menampilkan path config/DB, model aktif,
  gateway, dan status `NINE_ROUTER_API_KEY` tanpa pernah mencetak nilainya.

## Baca/tulis hemat & JIT (`v0.3`)

- **AST Zoom Lens (`read_zoom`)**: `level` `L0` (map simbol + rentang baris),
  `L1` (interface/import/docstring), `L2` (body penuh satu atau beberapa simbol
  via `symbol="foo,bar"` atau newline), dan `L3` (raw penuh). Python memakai
  `ast`; JS/TS memakai scanner lokal tanpa dependency eksternal dengan fallback
  regex. Parse error dikembalikan sebagai fallback berisi nomor baris dan penanda
  area error; fallback malformed tidak menandai baris sebagai visible. Hasil
  `read_zoom` discrub vault, dibatasi receipt/output guard, dan tercatat di File
  Ledger; L2 multi-simbol mencatat union rentang eksak per simbol (bukan rentang
  pembungkus), dan `[REF:]` parsial hanya dikembalikan bila semua subrange yang
  diminta sudah tercakup range terlihat aktif.
- **`patch_symbol`**: mengganti satu simbol dari deklarasi penuh, body-only, atau
  unified diff (Python/JS/TS). Placeholder vault hanya di-restore bila berasal
  dari file target, sintaks divalidasi sebelum file ditimpa, Path Guard dan
  konfirmasi path terproteksi tetap berlaku, dan File Ledger disinkronkan dengan
  hash baru serta visible range diinvalidasi (`in_active_context=False`).
- **`ripgrep`**: pencarian teks read-only di workspace memakai `rg` bila tersedia
  (fallback regex Python per baris bila tidak ada), menghormati `watcher_ignore`,
  `guard.deny_paths`, `glob`, `case_sensitive`, dan `max_results`, serta menyimpan
  output besar sebagai receipt `RCPT-XX` setelah discrub vault.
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

## Kapsul konteks, File Ledger & resume sesi (`v0.4`)

- **Kapsul 3-layer**: `pinned_prefix` (versi, model, system prompt, hash toolset),
  `frozen` (snapshot epoch, repo map L0, handoff checkpoint), dan `window`
  (transcript aktif). Ambang flush = `context_limit - output_limit -
  safety_margin_tokens` (default `120000 - 16000 - 4000 = 100000` token). Flush
  epoch bersifat atomik dan membuat snapshot baru; capsule yang tetap melebihi
  ambang dilaporkan eksplisit sebagai over-cap.
- **File Ledger**: pembacaan ulang konten yang sama mengembalikan `[REF:]` hanya
  jika seluruh rentang yang diminta sudah visible di lane aktif. Perubahan
  eksternal kecil (<50% estimasi token full file) dikirim sebagai unified diff;
  rentang visible dicatat dari hunk new-side diff yang benar-benar dikirim.
  Request diff full-file mempertahankan perilaku legacy visible penuh. Validasi
  rentang ketat: `start < 1`, `end < start`, `start/end > total`, atau rentang
  non-sentinel pada file kosong ditolak (pembacaan seluruh file kosong tetap
  didukung).
- **Resume/restart**: sesi yang dibuka kembali memakai `resume_session` dan
  `reconstruct_capsule_on_restart` untuk membangun ulang pesan system + window
  beserta pasangan tool-call/result; snapshot epoch awal hanya dibuat bila belum
  ada. `close()` idempoten dan menutup koneksi SQLite serta `aclose()` klien milik
  sendiri (bukan klien eksternal yang diinjeksi).

## Laporan Usage & kesadaran token (`v0.4`)

### Usage report & CSV (FR-14)

```powershell
uv run delta-harness usage --days 7
uv run delta-harness usage --days 14 --csv --output usage.csv
uv run delta-harness usage --days 1 --today 2026-12-24 --rate 16000
```

- Rentang yang didukung: `1`, `7`, `14`, dan `30` hari (inklusif). Opsi lain:
  `--usage-db`, `--config`, `--rate`, `--rate-date`, `--today`, `--output`.
- Laporan hanya membaca baris `source='delta_harness'` agar tidak dobel dengan
  sumber lain, dan menampilkan nama sumber pada header sesuai laporan.
- Biaya bersifat **estimasi**: `cost_usd_est` telemetri bila ada, selain itu
  harga `models.*` di config atau `model_pricing_history`; kurs diambil dari
  `exchange_rates` terbaru dengan tanggal `<= recorded_date`. Field harga/kurs
  `null` atau invalid tidak membuat crash; nilai yang tidak diketahui ditampilkan
  `tidak diketahui`/sel kosong. Jika sebagian event known dan sebagian unknown,
  subtotal known tetap dipertahankan.
- CSV memakai 14 kolom: `date, source, provider, model, agent_tier, requests, input_tokens, cached_tokens, output_tokens, cost_usd, cost_idr, usd_idr_rate, rate_date, usage_status`.
- Formatter teks/CSV selalu discrub vault (memakai `LocalTokenVault` baru bila
  vault tidak diberikan). Slash interaktif `/usage [1|7|14|30]` mencetak laporan
  lokal tanpa memanggil LLM.

### Awareness & budget (FR-16..20)

- `/context` menampilkan estimasi token dalam 5 bagian: **System prompt**,
  **Skema tool** (schema yang benar-benar dikirim setelah `denied_tools`), **File**,
  **Log**, dan **Riwayat**. Semua angka diberi label estimasi.
- `PreSendEstimator` memberi peringatan sebelum `client.chat` jika estimasi
  request > 2× median sesi.
- `BudgetGuard` memberi peringatan 50%/80% sekali per ambang. Ambang tugas reset
  tiap task; ambang harian sekali per guard/sesi dan membaca telemetri
  `global_usage.db`.
- `CacheBreakAlarm` memberi peringatan bila cache hit turun >30 poin dan
  membandingkan `pinned_prefix_hash` untuk mendeteksi perubahan prefix.
- `TaskTokenSummary` mencetak total token task beserta 3 sumber terbesar saat task
  selesai.

## Planner–Executor, memori & fitur lanjutan `v0.4`

- **FR-28 — Swappable model binding per lane**: lane `planner` dan `executor`
  memiliki model, pinned prefix, epoch, capsule, dan transcript sendiri;
  binding disimpan di tabel `lane_bindings` dan dipulihkan saat resume. Sesi
  single-lane lama tetap kompatibel (validasi `sessions.pinned_prefix_hash`
  dan migrasi additive).
- **FR-29 — Plan approval & eskalasi**: Planner dibatasi ke `inspect_receipt`,
  `rehydrate_ref`, `read_zoom` (L0–L2), dan `ripgrep` di schema maupun runtime.
  Plan artifact `PLAN-XX` dipotong sesuai `max_plan_tokens`, discrub vault, dan
  wajib disetujui lewat `/build`. Eskalasi otomatis terjadi pada error sama
  kedua (atau konflik rencana/kode), maksimal `max_escalations` per tugas;
  rencana revisi kembali ke status draft dan wajib disetujui ulang, sementara
  kegagalan ketiga dengan error sama dihentikan Loop Guard.
- **FR-10/FR-26 — Handoff & checkpoint**: `/handoff`/`/new` memanggil
  `worker_free` dan menimpa `AGENTS_CHECKPOINT.md` secara atomik dengan 5 blok
  terbatas. Checkpoint tetap dibaca sekali di Turn 1 (Blok 2) dan dilepas
  setelah Epoch Flush pertama. Penyelesaian task normal tidak menambah panggilan
  LLM.
- **FR-13 — `/explore`**: subagent memakai role `subagent` di lane `worker`
  dengan tool read-only; hanya ringkasan scrubbed yang masuk konteks utama dan
  baris `agent_tasks` dicatat.
- **FR-27 — Auto-learnings**: `compiler/memory.py` mencatat error
  ter-normalisasi ke SQLite (cold), mengusulkan rule setelah ≥2 hit atau 1 hit
  untuk kategori fatal (`deprecated_api`, `runtime_env`, `security`), dan hanya
  menulis rule yang disetujui ke `AGENT_LEARNINGS.md` (hard cap 30, eviction
  berbasis 60 hari, graduasi Tier 0 setelah 3 hit, ROI guard menurunkan `top_k`
  5→2 bila injeksi >3% budget sesi tanpa penurunan repeat error).
- **Pola vault kustom**: `vault.custom_patterns_file` (TOML) dimuat ke
  `LocalTokenVault` sebagai kandidat redaksi dengan perlindungan write-back
  origin-aware; file hilang atau regex/TOML invalid diabaikan.

## Delta Cockpit TUI (FR-32, Tahap A + B)

Fitur ini opsional dan tidak mengubah REPL maupun mode `--prompt`/non-interaktif.
`delta-harness tui` menjalankan shell Textual read-only di `src/delta_harness/tui/`:

- **Event adapter + reducer headless** (`tui/events.py`, `tui/adapter.py`,
  `tui/state.py`): event hanya membawa `ScrubbedText`; reducer menolak string
  mentah, membatasi panjang transcript/rail, dan bisa diuji tanpa Textual.
- **Hook di `HarnessSession`**: `event_hook`/`set_event_hook` memancarkan event
  streaming (setelah drain/scrub yang sama), tool call/result, receipt, usage,
  peringatan (pre-send, budget, cache, eskalasi), retry/fallback, epoch flush
  (`context_limit`/`model_swap`), busy, dan hasil turn. Tanpa hook, perilaku
  CLI tidak berubah; error pada hook diabaikan agar tidak memengaruhi agent.
- **Worker thread khusus**: `HarnessSession` (termasuk SQLite) dibuat, dipakai,
  dan ditutup di satu thread; UI menerima event lewat queue thread-safe dan
  memompa maksimal 200 event per tick agar tetap responsif saat streaming.
- **Top Bar**: nama DeltaHarness, badge lane `EXEC`/`PLAN`, sesi, model, epoch,
  dan status 9Router (`ok`/`retry`/`error`/`tidak diketahui`) dari state nyata.
- **TIMELINE (Delta Rail)**: per turn dan epoch menampilkan tool call/result,
  zoom (`read_zoom`), `[REF:]`, `[SEC_XX]`, receipt, patch (`patch_symbol`,
  `write_file`, `replace_text`), JIT rules (aktif/tersedia, tanpa duplikasi),
  retry/fallback, peringatan budget/cache, Loop Guard, dan pembatalan.
- **Transcript**: blok user, tool, Token Vault, receipt, diff berwarna, jawaban
  Markdown yang di-escape aman, peringatan, ringkasan tugas (`ReportEvent`),
  serta error `path_denied`/`confirmation_denied` yang jelas; jawaban akhir
  tidak terduplikasi setelah ringkasan tugas.
- **Delta Inspector read-only** bertab `Kapsul`/`Ledger`/`Receipts`/`Usage`
  (`Ctrl+1..4`, klik tab, `Ctrl+B` toggle): kapsul 3-layer, total/fence token,
  hash, budget/cache, File Ledger, JIT rules, receipt, Token Vault, ringkasan
  `/context` dan `/usage`.
- **Layout responsif**: ≥120 kolom menampilkan Rail + Transcript + Inspector
  berdampingan; 80–119 kolom menyembunyikan Rail/Inspector dengan strip ringkas
  dan Inspector overlay penuh saat dibuka; <80 kolom hanya Transcript/Composer
  dengan Inspector overlay; perpindahan tier mereset overlay. Pada lebar <120
  kolom, top bar dan status bar menjadi 2/3 baris eksplisit agar semua field
  (termasuk nilai `tidak diketahui`) tetap terlihat tanpa terpotong; mulai 130
  kolom Rail melebar (32) agar entri patch muat satu baris.
- **Composer multiline** (`CockpitComposer`): `Enter` mengirim,
  `Shift+Enter`/`Ctrl+J`/`Ctrl+Enter` menambah baris baru. Palet `/` dan `Ctrl+P`
  hanya berisi 14 perintah yang benar-benar ada (`/context`, `/usage`, `/plan`,
  `/build`, `/planner`, `/executor`, `/swap`, `/revise`, `/cancel`, `/handoff`,
  `/new`, `/explore`, `/learnings`, `/exit`); `Up`/`Down` memilih, `Tab`/`Enter`
  melengkapi, `Esc` menutup palet.
- **Status bar**: bar konteks, cache hit, estimasi biaya Rp, turn, status usage,
  plus spinner ASCII dan lama waktu saat sibuk. `Esc` membatalkan turn aktif
  tanpa menutup sesi/klien (`Turn dibatalkan oleh pengguna (Esc).`) dan prompt
  berikutnya tetap bisa dikirim.
- **Keamanan**: semua teks dinamis di-escape (Textual `Text`, `markup=False`,
  ASCII-safe), streaming melewati scrub/drain yang mencegah secret terpotong
  antar-chunk, dan teks prompt konfirmasi di-scrub sebelum masuk modal.
- **Modal konfirmasi (Tahap B)**: shell memakai modal perintah penuh yang bisa
  di-scroll, cwd, timeout, dan penanda "tanpa sandbox OS" (tanpa daftar path
  tersentuh); penulisan path terproteksi memakai modal serupa. Fokus awal
  selalu di **Tolak**; `Esc`, `/exit`, `Ctrl+C`, atau error UI = tolak; izin
  hanya berlaku untuk satu panggilan tool. `confirm_fn` menunggu jawaban UI dari
  worker thread tanpa deadlock dan selalu selesai sebagai tolak saat keluar.
- **Kartu rencana (Tahap B)**: `PLAN-XX` menampilkan status/approval dan tombol
  Approve (`/build`), Revisi (`/revise`, mengisi composer), serta Batal
  (`/cancel`); tombol otomatis nonaktif saat status rencana berubah.
- **Belum ada**: detail receipt interaktif, dan fitur di luar FR-32/v0.4.

## Belum diimplementasikan / batasan

- **FR-25 — License Gate & BYOK Isolation**: berstatus **Ditunda** di PRD dan
  memang tidak diimplementasikan; isolasi BYOK/API key yang ada tetap berlaku.
- Fitur `v0.5` (`/mode`, Workflow Runner) dan `v0.6` (multi-agent blackboard,
  file mutex lock) belum ada; **Delta Cockpit TUI** sudah mencakup Tahap A + B
  (lihat bagian di atas).
- Auto-learnings mengevict rule berdasarkan umur inactivity; deteksi perubahan
  versi dependency belum diotomatiskan.
- Gate benchmark live `v0.1`–`v0.4` belum tercatat lolos; benchmark mock selalu
  `gate_valid=false`.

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

- **Sandbox OS belum ada.** Setiap perintah `shell` wajib menampilkan perintah
  utuh dan meminta **konfirmasi manual** pengguna sebelum dijalankan; selain
  `y`/`yes` (termasuk EOF / non-interaktif) dianggap ditolak.
- Environment subprocess dibersihkan: `NINE_ROUTER_API_KEY` dan variabel sensitif
  lain tidak diwariskan; `PYTHONUTF8=1` dipaksa.
- `harness.config.json` dan `.delta_harness/**` tidak pernah bisa ditulis tool.
  Path terproteksi (`AGENTS.md`, `SECURITY.md`, `.git/**`, file CI,
  `package.json`, `pyproject.toml`, dll.) butuh konfirmasi manual.
- **Local Token Vault**: secret diganti placeholder `[SEC_XX]` sebelum keluar ke
  model, konsol streaming, atau SQLite. Deteksi mencakup prefix umum, credential
  URL, keyword assignment (nilai ber-kutip/bertanda baca, prefix env/underscore,
  auth scheme tak dikenal, bentuk plural), JSON/repr bersarang (termasuk string
  polos dan escape `\"`/`\'`/`\u0022`/`\u0027`), serta key JSON dengan Unicode,
  spasi, atau plural melalui normalisasi—tanpa menambah nama suffix/allowlist
  baru. Placeholder `[SEC_n]` single-digit maupun multi-digit dikenali guard;
  restore hanya boleh ke file asal, sedangkan argumen shell dan HTTP tidak pernah
  menerima placeholder.
- **Streaming aman**: delta yang memecah secret antar-chunk ditahan dan discrub
  sebagai satu konteks sebelum dicetak; retry/fallback tidak menduplikasi output
  yang sudah ditampilkan dan delta setelah partial yang gagal tidak diputar ulang.
- **Router & telemetri**: nilai `NINE_ROUTER_API_KEY` diredaksi eksplisit dari
  pesan error/HTTP/transport/SSE sebelum `vault.scrub`; parser SSE mendukung
  `data:` multi-line, comment/non-data lines, dan melaporkan JSON malformed atau
  event `error` sebagai `RouterError` yang sudah discrub. Setiap request logis
  mencatat tepat satu baris usage (sukses, retry, fallback, gagal, maupun
  exception callback/validasi); identifier seperti `request_id`, `session_id`,
  `project_hash`, `gateway_version`, `lane`, dan `flush_reason` discrub sebelum
  disimpan/didedup. Baris usage hanya dianggap dobel jika `source` dan
  `request_id` (hasil scrub) sama.
- **Guard loop**: placeholder `[SEC_1]`/`[SEC_42]` dinormalisasi sehingga
  perubahan ID tidak bisa mem-bypass deteksi error berulang.
- `PRD.md` bersifat frozen; jangan diubah tanpa izin pemilik.

## Struktur singkat

| Path | Isi |
| --- | --- |
| `src/delta_harness/router.py` | Adapter 9Router: streaming/SSE, retry/fallback, normalisasi usage, redaksi error, telemetri FR-05 |
| `src/delta_harness/usage.py` | Laporan usage 1/7/14/30 hari, estimasi biaya & kurs, teks/CSV (FR-14) |
| `src/delta_harness/awareness.py` | `/context`, PreSendEstimator, CacheBreakAlarm, budget warning, TaskTokenSummary (FR-16..20) |
| `src/delta_harness/ledger/` | Skema + helper SQLite (`ledger.db`, `global_usage.db`), kapsul 3-layer, epoch flush, File Ledger |
| `src/delta_harness/compiler/` | Local Token Vault, Tier 0 pre-compiler, `repo_map` L0, `jit_rules`, helper ignore/glob |
| `src/delta_harness/tools/` | `path_guard`, `receipts`, `files`, `shell`, `schemas`, `ast_zoom`, `read_zoom`, `patch_symbol`, `ripgrep` |
| `src/delta_harness/guard.py` | FR-11: budget, loop guard, pagar konteks, normalisasi error |
| `src/delta_harness/cli.py` | CLI/TUI single-lane, resume sesi, Meter Token, `/usage`, `/context`, export |
| `src/delta_harness/tui/` | Delta Cockpit Textual opsional: events, adapter, reducer, palette, render, app (Tahap A) |
| `benchmarks/bench_ab.py` | Benchmark A/B/C (mock & live) |
| `benchmarks/bench_compare.py` | Benchmark 3-harness × 3 skenario (mock & live, Gate v0.1) |
| `benchmarks/compare_*.py` | Fixture + pytest asli, adapter/provisioning OpenCode 2.6.4/DCP 3.2.2, agregasi & Gate |
