# DeltaHarness (`v0.5` — paket `0.4.0`)

Harness coding single-lane hemat token untuk Windows, dengan default
multi-provider yang dikonfigurasi lewat `/connect` (`uv run delta-harness connect`)
tanpa mewajibkan 9Router: OpenAI, Anthropic native (`/v1/messages`), Gemini,
OpenRouter, DeepSeek, Groq, Mistral, Ollama, serta provider `custom`. Gateway
lokal **9Router** (`http://localhost:20128/v1`, kompatibel OpenAI Chat
Completions) tetap tersedia sebagai preset/legacy config.

Fitur inti mencakup adapter 9Router dengan streaming/retry/fallback dan telemetri,
ledger SQLite, Action Receipts (`RCPT-XX`), Tier 0 pre-compiler, Local Token Vault
(termasuk pola TOML kustom), Path Guard, Guard anggaran/loop/konteks, kapsul konteks
3-layer dengan resume sesi, CLI/TUI dengan Meter Token, AST Zoom Lens (`read_zoom`)
multi-simbol, `patch_symbol`, `ripgrep`, `glob`/`list_dir`/`delete_file`, serta
`websearch`/`webfetch` (konfirmasi manual), repo map L0, JIT Rule Injector, laporan
usage `/usage` (FR-14), kesadaran token/budget (FR-16..20), dual-lane
Planner–Executor dengan plan approval dan eskalasi (FR-28/29), subagent eksplorasi
`/explore` (FR-13), handoff/checkpoint via `worker_free` (FR-10/26), serta
auto-learnings dengan promotion gate (FR-27), dan Delta Cockpit TUI read-only
opsional (FR-32 Tahap A + B + C, extra `tui`).

## Prasyarat

- Windows 10/11 (PowerShell atau `cmd.exe`)
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- 9Router lokal berjalan di `http://localhost:20128/v1` (hanya bila memakai
  provider 9Router atau config legacy `"gateway"`; provider lain tidak butuh 9Router)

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

Key provider lain dibaca dari environment yang ditunjuk `{env:NAMA}` pada
`api_key` provider (mis. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY`). Alur utama: `uv run delta-harness connect <provider>
[--name <auth-name>] [--model <id>]` (atau `/connect [provider] [auth-name]`
di REPL/TUI) memilih provider, meminta API key tersamar (`getpass`; di TUI
memakai modal password), mengambil daftar model provider (best-effort
`GET /models` / `/v1/models`, bisa juga ketik id manual), lalu menerapkan
provider+model ke **Planner dan Executor** sekaligus. Key disimpan ke
`~/.delta_harness/auth.json` dengan izin privat best-effort (`chmod 600` di
POSIX, `icacls` di Windows) dan dirujuk sebagai `"api_key": "{auth:nama}"`
serta terikat ke `base_url` saat disimpan; jika `base_url` provider berbeda,
resolver menolak tanpa mengirim request. Key literal di config yang di-track git
memicu peringatan tanpa mencetak nilainya, dan config berisi key literal atau
`auth.json` tidak dapat dibaca tool (`config_contains_key` / `auth_store`).
Override home global untuk pengujian: `DELTA_HARNESS_HOME`.

## Konfigurasi & provider (`v0.5`)

### Resolusi config (satu sumber, tanpa merge)

Urutan pencarian bila `--config` tidak diberikan:

1. Config proyek terdekat: `harness.config.jsonc` atau `harness.config.json`
   (menelusuri direktori induk dari workspace).
2. Config global: `~/.delta_harness/config.jsonc` atau `~/.delta_harness/config.json`.
3. Config default bawaan paket (`src/delta_harness/default_config.json`).

Config tidak pernah digabung antar-level: field wajib yang hilang di config
proyek adalah error, bukan warisan global/default. Dua file `.jsonc` dan `.json`
di level yang sama dianggap ambigu. Format JSONC didukung (komentar `//`/`/* */`
dan trailing comma). `uv run delta-harness init [--force] [--json] [--config]`
membuat config proyek dari template; `uv run delta-harness config [--json]`
menampilkan sumber/path/workspace aktif, dan `status` menampilkan `Config source:`.
Default paket/`init` bersifat provider-agnostic: tidak ada `gateway`, `worker_free`,
atau ID model karangan; binding `planner`/`executor` kosong dan diisi oleh
`/connect` (atau `connect`). Konfigurasi lama `"gateway"` (tanpa `"providers"`)
tetap berjalan dan memakai buffer gateway 2000 token; saat `/connect` dijalankan,
migrasi ke `providers.9router` ditawarkan dengan backup `<config>.bak` yang
mempertahankan komentar JSONC.

### Contoh config JSONC multi-provider

```jsonc
{
  // Satu provider dipilih per binding lewat "provider": "<nama>".
  "providers": {
    "9router": {
      "preset": "9router",
      "type": "openai-compatible",
      "base_url": "http://localhost:20128/v1",
      "api_key": "{env:NINE_ROUTER_API_KEY}",
      "gateway_prompt_buffer_tokens": 2000, // default 2000 untuk 9Router
    },
    "openai": {
      "preset": "openai",
      "type": "openai-compatible",
      "base_url": "https://api.openai.com/v1",
      "api_key": "{env:OPENAI_API_KEY}",
      // opsional: "in_memory"/"24h" (prompt_cache_retention) atau "30m"/"12h" (prompt_cache_options.ttl)
      // "prompt_cache_ttl": "24h",
    },
    "anthropic": {
      "preset": "anthropic",
      "type": "anthropic", // native /v1/messages, x-api-key, anthropic-version
      "base_url": "https://api.anthropic.com",
      "api_key": "{env:ANTHROPIC_API_KEY}",
      "anthropic_version": "2023-06-01", // opsional, default ini
      "prompt_caching": true, // cache_control pada system/tools
      "prompt_cache_ttl": "5m", // "5m" (default) atau "1h"; dikirim sebagai cache_control.ttl
      "gateway_prompt_buffer_tokens": 0, // default non-9Router = 0
    },
    "gemini": {
      "preset": "gemini",
      "type": "openai-compatible",
      "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
      "api_key": "{env:GEMINI_API_KEY}",
    },
    "openrouter": {
      "preset": "openrouter",
      "type": "openai-compatible",
      "base_url": "https://openrouter.ai/api/v1",
      "api_key": "{env:OPENROUTER_API_KEY}",
    },
    "deepseek": {
      "preset": "deepseek",
      "type": "openai-compatible",
      "base_url": "https://api.deepseek.com",
      "api_key": "{env:DEEPSEEK_API_KEY}",
    },
    "groq": {
      "preset": "groq",
      "type": "openai-compatible",
      "base_url": "https://api.groq.com/openai/v1",
      "api_key": "{env:GROQ_API_KEY}",
    },
    "mistral": {
      "preset": "mistral",
      "type": "openai-compatible",
      "base_url": "https://api.mistral.ai/v1",
      "api_key": "{env:MISTRAL_API_KEY}",
    },
    "ollama": {
      "preset": "ollama",
      "type": "openai-compatible",
      "base_url": "http://localhost:11434/v1",
      // tanpa api_key; host lokal tidak butuh persetujuan
    },
    "custom": {
      "type": "openai-compatible", // base_url wajib untuk custom
      "base_url": "https://proxy.example.com/v1",
      "api_key": "{env:CUSTOM_PROXY_KEY}",
      "headers": { "X-Team": "delta" }, // opsional
      "gateway_prompt_buffer_tokens": 0, // opsional per provider
    },
  },
  "models": {
    "default_single_lane_role": "executor",
    "planner": {
      "provider": "openai",
      "id": "gpt-5.2", // contoh id; sesuaikan model yang tersedia
      "context_limit": 200000,
      "output_limit": 16000,
      "reasoning_effort": "high", // none|low|medium|high|xhigh|max
    },
    "executor": {
      "provider": "anthropic",
      "id": "claude-sonnet-4-5", // contoh id
      "context_limit": 200000,
      "output_limit": 16000,
      "reasoning_effort": "low", // disesuaikan ke kemampuan model/provider
      "fallback": { "provider": "openai", "id": "gpt-5.2" }, // lintas provider
    },
    "worker_free": [],
  },
  "runtime": { "global_usage_db": null },
}
```

Preset yang tersedia (semua endpoint terverifikasi ke dokumentasi resmi):

| Preset | Protokol | `base_url` default | Env key default |
| --- | --- | --- | --- |
| `9router` | OpenAI-compatible | `http://localhost:20128/v1` | `NINE_ROUTER_API_KEY` |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` | Anthropic native (`/v1/messages`) | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` |
| `gemini` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| `openrouter` | OpenAI-compatible | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `deepseek` | OpenAI-compatible | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| `groq` | OpenAI-compatible | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| `mistral` | OpenAI-compatible | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` |
| `ollama` | OpenAI-compatible | `http://localhost:11434/v1` | (tanpa key) |
| `custom` | `openai-compatible`/`anthropic` | wajib diisi | `api_key` opsional |

Perilaku penting:

- **Binding & fallback**: setiap `models.planner`/`models.executor` menunjuk
  `provider` yang harus ada di `providers`; `fallback` boleh string atau objek
  `{provider, id}` lintas provider (fallback tidak dipakai untuk role
  `fallback`/`worker_free` bila provider tidak dapat di-resolve).
- **Reasoning effort**: `reasoning_effort` menerima level kanonik `none`,
  `low`, `medium`, `high`, `xhigh`, `max` (alias legacy `minimal` → `low`,
  `auto` → default provider). `reasoning.py` menyesuaikan level per model dan
  provider: OpenAI memakai `reasoning_effort` (mis. `max` → `xhigh` di
  GPT-5.2+), Anthropic memakai `output_config.effort` + `thinking` adaptive/
  disabled sesuai model, Gemini/DeepSeek/Groq/Mistral/Ollama/OpenRouter
  memetakan level yang didukung masing-masing; provider custom/9Router/legacy
  meneruskan semua level. Field yang tidak didukung tidak dikirim dan catatan
  adaptasi ditampilkan oleh `/effort`.
- **Buffer usage per provider**: 9Router memakai `gateway_prompt_buffer_tokens`
  2000 secara default (bisa dioverride per provider); provider non-9Router
  default 0. Normalisasi usage Anthropic menjumlahkan total input =
  `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`, dan
  varian cache DeepSeek/OpenRouter dinormalisasi ke `cached_tokens`/
  `cache_write_tokens`/`t_miss`.
- **Prompt caching Anthropic**: `prompt_caching: false` dapat mematikannya;
  request non-stream/stream, tool use, dan normalisasi `stop_reason`/`usage`
  ditangani adapter native. `prompt_cache_ttl` (`"5m"` default atau `"1h"`)
  dikirim sebagai `cache_control: {"type": "ephemeral", "ttl": ...}` pada
  request dan tool terakhir yang memakai cache.
- **Prompt cache TTL & hitung mundur**:
  - **Anthropic SDK**: `prompt_cache_ttl` menerima `"5m"` (300 dtk) atau
    `"1h"` (3600 dtk); TTL eksplisit dikirim di `cache_control.ttl`.
  - **OpenAI SDK / OpenAI-compatible**: `prompt_cache_ttl: "in_memory"` atau
    `"24h"` dikirim sebagai `prompt_cache_retention`; `"30m"`/`"12h"` dikirim
    sebagai `prompt_cache_options: {"ttl": ...}`. Tanpa konfigurasi, field
    OpenAI tidak dikirim (kompatibilitas 9Router/DeepSeek/custom tetap terjaga)
    dan countdown memakai default lokal yang ditandai `estimasi` (DeepSeek 65
    dtk, OpenAI-compatible lain 5 menit). Durasi generik seperti `"2m"`/`"65s"`
    hanya dipakai untuk countdown lokal. Config legacy `gateway` dapat memakai
    `gateway.prompt_cache_ttl` atau `runtime.prompt_cache_ttl`.
  - **Hitung mundur**: setiap response menghitung `cache_expires_at` dari waktu
    mulai request yang menulis atau membaca cache (hit/write me-refresh TTL;
    cache read/write = 0 berarti `cache miss`). Meter CLI menampilkan
    `Cache TTL: MM:SS tersisa (...)`, lalu `Cache TTL: 00:00 (habis -> cache
    miss)` saat kedaluwarsa; status bar TUI menampilkan countdown live di
    samping persentase cache (mis. `cache 71% 04:32`) dan berubah menjadi
    `cache 71% miss` saat habis. Untuk provider tanpa jaminan TTL eksplisit,
    countdown bersifat estimasi lokal dan bisa lebih cepat/lebih lambat dari
    eviction provider sebenarnya. `prompt_caching: false` menampilkan
    `nonaktif`/`off` dan tidak mengirim cache control.
- **Persetujuan host**: `{env:...}`/`{auth:...}` untuk host non-resmi (bukan
  host official preset/localhost) meminta persetujuan sekali per proyek dan
  disimpan di file global `~/.delta_harness/trusted_hosts.json` yang terikat ke
  `project + provider + scheme + host + port`; file workspace
  `.delta_harness/trusted_hosts.json` diabaikan/diperlakukan tidak tepercaya.
  Mode `-p`/non-interaktif gagal lebih awal dengan pesan persetujuan; key tidak
  pernah ditulis ke file persetujuan. Request ber-API key ke `http://` non-lokal
  (selain localhost/127.0.0.1) ditolak sebelum HTTP, termasuk saat
  `allow_insecure_host_keys` aktif.
- **Retry & backoff router**: `router.max_retries`/`runtime.max_retries`
  (default `2`) dan `retry_backoff_sec` (default `0.5` detik) dibaca dari
  config (`router` > `runtime` > `gateway`); jeda retry eksponensial
  `backoff * 2**retry` dengan batas 30 detik. Nilai non-negatif divalidasi;
  argumen constructor eksplisit tetap menang dan `reload_config` me-refresh
  nilainya.
- **Guard limits**: `guard.max_turns_per_task`, `max_tokens_per_task`,
  `max_same_error`, dan `max_tokens_per_day` dapat diatur user dan divalidasi
  sebagai integer positif di config maupun `BudgetGuard.reload_config`.
- **Cache gratis**: provider atau binding model dapat menandai
  `cache_free: true` (atau `price_cache_read_per_1m`/`price_cache_write_per_1m`
  = 0); biaya cache read/write menjadi nol di meter, laporan usage, dan status
  bar TUI menampilkan penanda `(gratis)`/`gratis`.
- **Model free**: id model yang mengandung `:free` (mis. `qwen/qwen3:free`)
  diterima sebagai id utuh oleh `/connect`/`/model` dan config provider
  berbayar-nol (`price_*_per_1m: 0`, `cache_free: true`) valid.
- **Error terminal**: key kosong/tidak ditemukan atau HTTP 401 tidak di-retry dan
  tidak fallback; pesan menyebut provider dan remediasi
  (`/connect <provider>` atau `delta-harness connect <provider>`). Error jalur
  non-legacy tidak memakai awalan `9Router error:`.
- **Biaya kecil**: format biaya adaptif sehingga nilai USD/IDR positif yang
  sangat kecil tidak tampil sebagai `0.00` (format normal tetap seperti
  `Rp 1.47`, `Rp 93,87`, `estimasi Rp 12.50`).
- **Scrub key**: key provider yang ter-resolve didaftarkan ke `LocalTokenVault`
  sehingga ikut discrub di prompt, transcript, SQLite, export, pesan error, dan
  environment shell (nama env `{env:...}` provider juga dibersihkan dari child).
- **Legacy `gateway`**: config lama tanpa `providers` tetap dianggap provider
  `9router` (buffer 2000) dan tidak memerlukan field `provider` di binding.
- **Cakupan uji**: seluruh preset/adapter diuji lewat mock transport/unit test
  offline; pengujian live dengan API key asli tiap provider belum dilakukan.

## Menjalankan tes

```powershell
uv run pytest -q
```

Suite tes berjalan offline (tanpa 9Router/API key). Baseline saat ini:
**1102 passed, 4 skipped** (~7,3 menit; 4 skip = symlink tidak diizinkan Windows).

## Menjalankan CLI/TUI

```powershell
uv run delta-harness
uv run delta-harness init
uv run delta-harness config
uv run delta-harness status
uv run delta-harness info
uv run delta-harness connect openai --name openai
uv run delta-harness model
uv run delta-harness --session S-123
uv run delta-harness --mode coding --session S-123
uv run delta-harness --prompt "jelaskan struktur proyek" --non-interactive
uv run delta-harness export --output audit.json
uv run delta-harness tui --session S-123
uv run delta-harness --help
```

- Model aktif berasal dari `models.executor`/`models.planner` yang diisi lewat
  `/connect`/`connect` (default paket tidak berisi ID model karangan). Override
  dengan `--model` atau `--config`.
- `--session`/`-s <id>` membuat sesi baru atau melanjutkan sesi yang sudah ada.
  Resume memvalidasi `pinned_prefix_hash` (model, system prompt, toolset, versi);
  mismatch menghasilkan error yang jelas, bukan crash. Riwayat pesan dan pasangan
  tool-call direkonstruksi dari ledger tanpa `insert_session` ganda.
- Toolset terkunci per sesi: `read_file`, `write_file`, `replace_text`, `shell`,
  `inspect_receipt`, `rehydrate_ref`, `read_zoom`, `patch_symbol`, `ripgrep`,
  `websearch`, `webfetch`, `glob`, `list_dir`, `delete_file`. Alias input yang
  diterima: `web_search`, `fetch`/`web_fetch`, `list`/`ls`/`list_directory`,
  `delete`/`delete_path`.
- Setiap pesan pengguna membuat `task_id` di `.delta_harness/ledger.db`
  (`execution_transcript` + `tasks`). Status task mencakup `active`, `completed`,
  `paused`, dan `cancelled` (termasuk saat `KeyboardInterrupt`/`CancelledError`).
- `--non-interactive` atau `-p/--prompt` hanya untuk query non-shell; perintah
  shell dan path terproteksi tetap ditolak bila tidak ada konfirmasi manual.
- Slash command interaktif:
  - `/context` dan `/usage [1|7|14|30]` lokal tanpa memanggil LLM.
  - `/mode [coding|workflow|multi-agent]` menampilkan mode aktif/daftar mode
    atau mengganti mode eksekusi. Pergantian mode memperbarui
    `sessions.active_mode`, mereset prompt/skema tool/pinned prefix kedua lane,
    dan memicu epoch flush `mode_switch`; `coding` dan `multi-agent` aktif,
    sedangkan `/mode workflow` tetap ditolak (nonaktif) sampai sandbox OS
    tersedia. Mode `multi-agent` memakai `spawn_subagent` (worker terisolasi),
    `blackboard_read`/`blackboard_write`, dan `merge_artifacts` (khusus
    Supervisor).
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
  - `/model [nomor|provider:id] [--all|all|semua] [--role planner|executor]
    [--planner|--executor]` menampilkan binding model dari config atau mengganti
    model lane aktif/lintas-role; perubahan disimpan ke config aktif (JSONC
    komentar dipertahankan) dan lane yang berubah di-flush `model_swap`.
    `/planner <model>` dan `/executor <model>` juga menyimpan perubahan role.
  - `/effort [none|low|medium|high|xhigh|max]` menampilkan requested/effective/
    wire level yang didukung untuk lane aktif, atau mengganti
    `models.<lane>.reasoning_effort` (JSONC dipertahankan; legacy gateway hanya
    berlaku untuk sesi) lalu memuat ulang client/binding live.
  - `/connect [provider] [auth-name]` menjalankan alur provider → base_url
    (terisi, bisa diedit) → key tersamar → pilih model (daftar fetch/manual) →
    terapkan ke Planner+Executor; config global `~/.delta_harness/config.jsonc`
    dibuat bila proyek belum punya config, dan config legacy `gateway`
    ditawarkan migrasi dengan backup `.bak`.
    `/connect` ditolak di mode non-interaktif. CLI `model <seleksi>` juga
    menyimpan dengan flag role/all; `model` tanpa seleksi tetap menampilkan daftar.
  - **Live reload**: setelah `/connect`, `/model`, atau `/effort` di sesi
    REPL/TUI yang sedang berjalan, config, binding Planner/Executor, client
    router (tanpa mengganti transport/callback), API key (langsung didaftarkan
    ke vault), guard/meter, dan state host yang disetujui dimuat ulang tanpa
    restart; request HTTP berikutnya langsung memakai `base_url`, key, dan
    reasoning effort baru. Config global `~/.delta_harness/config.jsonc`
    menjadi `config_path` aktif bila proyek belum punya config.
- **Alur `/connect` yang sama di CLI, REPL, dan TUI** (`connect`/`/connect`):
  1. **Provider** — `/connect` tanpa argumen menampilkan daftar provider
     (yang sudah ada di config + semua preset + `custom`) dan **tidak pernah
     otomatis memilih provider aktif**; input kosong/EOF membatalkan.
  2. **base_url** — selalu ditampilkan terisi (dari config/preset) dan bisa
     diedit; URL baru harus dikonfirmasi sebelum langkah API key. Provider
     `custom` lebih dulu meminta **nama** dan **tipe**
     (`openai-compatible`/`anthropic`), lalu menyimpan entri atas nama tersebut
     tanpa penanda preset generik.
  3. **API key** — tersamar. Mengubah URL saja (key lama terikat ke URL lama)
     tidak memakai ulang key lama dan meminta key baru; mengganti key saja
     mempertahankan URL. Urutan ini memastikan tidak ada request (fetch model)
     atau penyimpanan key sebelum URL dikonfirmasi.
  4. **Model** — daftar hasil fetch maupun id manual, lalu diterapkan ke
     Planner+Executor.
  Keamanan URL: `http://` non-lokal (`localhost`/`127.0.0.1`/`::1` tetap
  diizinkan) ditolak; URL yang berbeda dari URL resmi preset (mis. URL
  penyerang di config proyek) selalu memunculkan **PERINGATAN** berisi host
  tujuan vs URL resmi dan butuh konfirmasi eksplisit sebelum key/request.
- **Model belum diisi** (default paket/`init`): sesi TUI/REPL tetap terbuka tanpa
  traceback, menampilkan arahan ke `/connect`; mengirim prompt sebelum
  terhubung mengembalikan pesan arahan yang sama (tanpa HTTP) sampai `/connect`
  selesai, lalu prompt bekerja normal.
- **Top bar TUI** menampilkan `provider:host` yang sebenarnya dari binding aktif
  (mis. `openrouter:proxy.example.test`, `9router:localhost:20128`), bukan
  label `9router:` tetap; provider/host yang belum terhubung tampil
  `belum terhubung`.
- **Cache TTL live**: status bar TUI menampilkan sisa umur cache
  (`cache 71% 04:32`) dan menghitung mundur saat idle; ketika habis teks
  berubah menjadi `cache 71% miss` (detail lengkap di Inspector Usage dan Meter
  Token CLI).
- Output streaming selalu discrub vault; token yang berpotensi menjadi bagian
  secret ditahan sampai aman, sehingga secret yang terpecah antar-chunk tidak
  bocor ke konsol.
- Meter Token menampilkan pemakaian konteks vs `context_limit`, cache hit ratio,
  turn/budget tugas, dan **estimasi** biaya sesi dalam IDR/currency model (ditandai
  estimasi; tampil `tidak diketahui` bila usage/tarif tidak tersedia).
- `export` mengekspor turn yang sudah discrub per lane, hash file, dan output
  receipt dalam JSON; `status`/`info` menampilkan path config/DB, model aktif,
  gateway, dan status `NINE_ROUTER_API_KEY` tanpa pernah mencetak nilainya.

## Mode eksekusi & Workflow (`v0.5`)

- **FR-21 — Unified 3-in-1 Mode Switcher (`/mode`)**: mode `coding`
  (default, toolset terkunci dengan `runtime.denied_tools` dan filter Planner
  read-only), `workflow`, dan `multi-agent` memakai katalog tool terisolasi
  (`modes.py`). `/mode` tanpa argumen menampilkan semua mode; `/mode coding`
  mengganti mode aktif, menyimpan `sessions.active_mode`, mereset system
  prompt/skema tool/pinned prefix kedua lane, lalu melakukan **Atomic Epoch
  Flush** `mode_switch` untuk lane `planner` dan `executor` (snapshot baru
  membawa `mode_at_epoch` dan `pinned_prefix_hash` mode baru). `/mode coding`
  memulihkan toolset terkunci; tool di luar mode aktif ditolak
  `mode_forbidden`, sedangkan tool mode workflow yang belum punya executor
  (`http_request`, `transform_json`) tetap gagal tertutup.
  **Mode `multi-agent` aktif** (FR-23): `spawn_subagent` menjalankan worker di
  salinan workspace sementara terisolasi (artefak di
  `.delta_harness/agents/<task_id>/artifacts`), `blackboard_read`/
  `blackboard_write` memakai tabel `blackboard_entries` dengan versi dan
  scrubbing, `merge_artifacts` hanya boleh dipanggil Supervisor (lane
  `executor`/`supervisor`) dan menolak konflik base-hash; `file_mutex_locks`
  berbasis SHA-256 dengan `BEGIN IMMEDIATE` mencegah dua worker menulis file
  yang sama. **Mode `workflow` tetap fail-closed**: `/mode`, `--mode`,
  `HarnessSession(mode=...)`, dan resume sesi tersimpan ditolak dengan pesan
  nonaktif yang menyebut sandbox/allowlist; tidak ada epoch flush/persistensi.
  Mode aktif dipakai sebagai `execution_mode` telemetri.
- **FR-22 — Workflow Runner & Strict Schema Validator**: `workflow.py`
  menyediakan `parse_strict_json` (menolak NaN/Infinity, duplicate key, code
  fence, dan trailing comma), validator JSON Schema ketat
  (`strict_validate_json`, `strict_validate_or_raise`,
  `validate_json_output`: `additionalProperties` default ketat, bool bukan
  integer/number, non-finite ditolak, `required`/`enum`/`pattern`/`items`/
  `uniqueItems`/`min`/`max`), serta `WorkflowRunner` yang menjalankan langkah
  dengan retry `max_attempts`, mencatat setiap percobaan ke `workflow_steps`
  (`running` -> `passed`/`schema_failed`/`aborted`), dan men-diskrub output
  serta error sebagai `ScrubbedText` sebelum masuk SQLite.
  **Mode workflow berstatus nonaktif/fail-closed** karena prasyarat sandbox OS
  ditunda: `/mode workflow`, `--mode workflow`, dan
  `HarnessSession(mode="workflow")` ditolak dengan pesan yang menyebut sandbox
  serta allowlist tanpa menjalankan tool/request apa pun. `WorkflowRunner` juga
  menolak berjalan dengan status runtime default; hanya status runtime yang
  eksplisit menyatakan sandbox + allowlist siap yang dapat menjalankannya.
- **CLI/REPL/TUI**: `uv run delta-harness --mode <coding|workflow|multi-agent>`;
  mode aktif disimpan di `sessions.active_mode` dan dipulihkan saat resume. Slash
  `/mode` tersedia di REPL, CLI, dan palet TUI. CLI `--mode workflow` keluar
  dengan kode 1 dan pesan nonaktif yang jelas; `--mode multi-agent` dapat dipilih.
- **Multi-Agent (FR-23, `v0.6`)**: worker hanya mendapat tool file read-only/edit
  aman + blackboard (tanpa shell/web/delete/merge); menulis file target memakai
  lock mutex sehingga worker kedua ditolak `file_locked`. Merge memeriksa
  `base_sha256` terhadap workspace utama, mendukung `fail_on_conflict` (default)
  dan `last_write_wins`, serta menolak path terproteksi/symlink. Artefak dan
  status task tersimpan di `agent_tasks`; merge setelah resume memuat artefak dari
  `.delta_harness/agents/<id>/artifacts`. Tes offline mencakup blackboard,
  lock konkuren multithread, konflik merge, integrasi sesi, dan bukti Gate v0.6
  (dua worker paralel tanpa konflik + biaya token per task vs single-agent).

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
- **`glob` / `list_dir`**: navigasi workspace read-only (`glob` menerima pola relatif
  seperti `**/*.py`; `list_dir` menandai direktori dengan `/` dan mendukung
  `recursive`). Keduanya memakai Path Guard, menghormati `watcher_ignore` dan
  `guard.deny_paths`, memangkas symlink/junction, serta membatasi hasil
  (`max_results` <= 5000) dengan receipt untuk output besar.
- **`delete_file`**: **selalu** meminta konfirmasi manual (default tolak),
  termasuk untuk satu file normal; direktori dan path terproteksi juga
  dikonfirmasi. `.git` dan seluruh isinya ditolak total, termasuk lewat
  penghapusan folder induk yang memuat `.git`. Path deny/never-write/`../`/
  absolut di luar workspace ditolak, workspace root ditolak, symlink/junction
  tidak pernah dihapus atau ditelusuri, dan tree yang memuat link ditolak.
  Registry File Ledger dibersihkan lewat `forget_path`.
- **`websearch` / `webfetch`**: pencarian web (default endpoint HTML DuckDuckGo,
  bisa diatur lewat `tools.websearch.endpoint`) dan pengambilan konten publik
  `http(s)`. Keduanya **selalu** meminta konfirmasi manual **sebelum aktivitas
  jaringan apa pun** (termasuk resolve DNS); tanpa persetujuan tidak ada DNS atau
  HTTP yang dijalankan. Query/URL/respons discrub vault; URL lokal/privat/
  link-local dan hasil DNS non-publik ditolak (SSRF guard), redirect divalidasi
  ulang allowlist (maks 3), ukuran/waktu dibatasi, HTML dikonversi ke teks, dan
  output besar menjadi receipt `RCPT-XX`. Allowlist jaringan opsional
  (`tools.network_allowlist`, `tools.web.allowlist`/`network_allowlist`,
  `tools.websearch`/`webfetch.allowlist`, `runtime.network_allowlist`, wildcard
  `*.domain`); kosong berarti publik-only. DNS di-resolve sekali per hop dan
  koneksi di-pin ke IP tervalidasi lewat network backend httpcore dengan
  hostname/SNI asli dipertahankan (menutup celah DNS rebinding).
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

## Delta Cockpit TUI (FR-32, Tahap A + B + C)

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
  dan status gateway/provider nyata (`provider:host`,
  `ok`/`retry`/`error`) dari state sesi, tanpa label `9router:` tetap.
- **TIMELINE (Delta Rail)**: per turn dan epoch menampilkan tool call/result,
  zoom (`read_zoom`), `[REF:]`, `[SEC_XX]`, receipt, patch (`patch_symbol`,
  `write_file`, `replace_text`), JIT rules (aktif/tersedia, tanpa duplikasi),
  retry/fallback, peringatan budget/cache, Loop Guard, dan pembatalan.
- **Transcript**: blok user, tool, Token Vault, receipt, diff berwarna, jawaban
  Markdown yang di-escape aman, peringatan, ringkasan tugas (`ReportEvent`),
  serta error `path_denied`/`confirmation_denied` yang jelas; rencana
  (`PLAN-XX`) dirender tepat sekali dari `PlanEvent` (tanpa duplikasi), dan
  label aksi `Approve/Revisi/Batal` hanya ada pada tombol `PlanCard`.
- **Panel command & notifikasi transient**: `/context`, `/usage`, `/model`,
  `/mode`, dan `/effort` menampilkan hasil di panel khusus (`#command-panel`)
  yang koeksis dengan inspector/status bar dan dapat ditutup dengan `Esc`,
  bukan kartu report yang membanjiri transcript. Error command atau format
  salah tampil di baris notifikasi transient (`#notice-line`) tanpa
  menumpuk kartu peringatan berulang; report tetap tersimpan di state untuk
  inspector dan pencarian.
- **Delta Inspector read-only & scrollable (Tahap A + 4)**:
  - Tab utama `Kapsul`/`Ledger`/`Receipts`/`Usage` (`Ctrl+1..4`, klik tab):
    kapsul 3-layer (baris Pinned dipecah agar tidak terlipat di panel sempit),
    total/fence token, hash, budget/cache, File Ledger + detail `REF`/rehidrasi
    (`file_id`, hash, rehydrate count, promote pending), detail receipt
    (`summary_pointer`, command, exit/tool/lane/epoch, `top_err`, byte saving,
    preview artifact), JIT rules aktif/tersedia beserta `risk_level`, ringkasan
    `/context` dan `/usage`.
  - Tab dalam `Plan`/`Learn`/`Check`/`Agent` (`Ctrl+5..8`, klik baris tab kedua):
    artefak rencana aktif + riwayat `plan_artifacts` (target, feedback),
    `agent_learnings` (kategori/status/hits/rule), `AGENTS_CHECKPOINT.md`
    (metadata + isi dibatasi), dan `agent_tasks`/`/explore` subagent.
  - Inspector memakai `VerticalScroll`; `PageUp`/`PageDown` (atau scroll mouse)
    menggeser isi; pindah tab mereset posisi scroll ke atas, dan `Ctrl+R`
    memuat ulang snapshot.
- **Layout responsif**: ≥120 kolom menampilkan Rail + Transcript + Inspector
  berdampingan; 80–119 kolom menyembunyikan Rail/Inspector dengan strip ringkas
  dan Inspector overlay penuh saat dibuka; <80 kolom hanya Transcript/Composer
  dengan Inspector overlay; perpindahan tier mereset overlay.
- **Composer multiline** (`CockpitComposer`): `Enter` mengirim,
  `Shift+Enter`/`Ctrl+J`/`Ctrl+Enter` menambah baris baru. Palet `/` dan `Ctrl+P`
  berisi 18 perintah nyata (`/context`, `/usage`, `/plan`, `/build`, `/planner`,
  `/executor`, `/swap`, `/revise`, `/cancel`, `/handoff`, `/new`, `/explore`,
  `/learnings`, `/model`, `/mode`, `/effort`, `/connect`, `/exit`);
  `Up`/`Down` memilih, `Tab`/`Enter` melengkapi, `Esc` menutup palet.
- **Status bar**: bar konteks, cache hit, estimasi biaya Rp, turn, status usage,
  plus spinner ASCII dan lama waktu saat sibuk. `Esc` membatalkan turn aktif
  tanpa menutup sesi/klien (`Turn dibatalkan oleh pengguna (Esc).`) dan prompt
  berikutnya tetap bisa dikirim.
- **Keamanan**: semua teks dinamis di-escape (Textual `Text`, `markup=False`,
  glyph aman), streaming melewati scrub/drain yang mencegah secret terpotong
  antar-chunk, teks prompt konfirmasi di-scrub sebelum masuk modal, dan input
  API key `/connect` memakai `Input(password=True)` tanpa echo/log. Setelah key
  disimpan, TUI mengambil daftar model di thread daemon latar lalu membuka
  `ConnectModelModal` (`#connect-model-input`/`#connect-model-save`; Enter
  memilih default, kosong/EOF=lewati, Esc=batal) dan menerapkan config provider
  pada worker.
- **Modal konfirmasi (Tahap B)**: shell memakai modal perintah penuh yang bisa
  di-scroll, cwd, timeout, dan penanda "tanpa sandbox OS"; penulisan path
  terproteksi memakai modal serupa. Fokus awal selalu di **Tolak**; `Esc`,
  `/exit`, `Ctrl+C`, atau error UI = tolak; izin hanya berlaku untuk satu
  panggilan tool.
- **Kartu rencana (Tahap B)**: `PLAN-XX` menampilkan status/approval dan tombol
  Approve (`/build`), Revisi (`/revise`, mengisi composer), serta Batal
  (`/cancel`); tombol otomatis nonaktif saat status rencana berubah.
- **Polish (Tahap 5)**:
  - **Tema gelap/terang**: `Ctrl+T` mengganti palet Rich + kelas `theme-light`
    pada widget, me-replay transcript dengan palet baru; preferensi `tui.theme`
    di config aktif dipakai saat TUI start.
  - **Keymap & bantuan**: katalog pintasan di `tui/keymap.py`, overlay bantuan
    `F1` (termasuk `Ctrl+P`, `Ctrl+B`, `Ctrl+1..8`, `PageUp/PageDown`, `Ctrl+F`,
    `F3`/`Shift+F3`, `Ctrl+M`, `Ctrl+S`, `Ctrl+T`, `Ctrl+,`).
  - **Pencarian transcript**: `Ctrl+F` membuka modal pencarian live
    (case-insensitive) atas state transcript yang sudah discrub; `Enter`
    melompat ke baris hasil di `RichLog`, footer menampilkan `cari "..." i/n`,
    `F3`/`Shift+F3` berpindah hasil.
  - **Preferensi**: `Ctrl+,` membuka modal preferensi yang menampilkan sumber
    config aktif (proyek/global/explicit/package) dan menyimpan `tui.theme` ke
    **satu** file config aktif tanpa merge; bila sumber aktif adalah package
    default, dibuat config global lengkap di `~/.delta_harness/config.json`.
  - **Pemilih sesi & model**: `Ctrl+S` menampilkan sesi ledger dan berpindah
    sesi (worker lama ditutup, sesi baru di-resume/di-mount); `Ctrl+M`
    menampilkan binding model dari config dan mengganti model lane aktif lewat
    `/model`.
- **Belum ada**: fitur di luar Tahap A–C/FR-32 (mis. License Gate/FR-25) dan
  eksekusi sandbox OS untuk mode workflow. FR-23 multi-agent sudah aktif di luar
  TUI. Pengujian TUI memakai Pilot/headless dengan mock transport.

## Belum diimplementasikan / batasan

- **FR-25 — License Gate (BYOK Isolation sudah diimplementasikan)**:
  License Gate berstatus **Ditunda** di PRD; **BYOK Isolation** sudah
  diimplementasikan dan diuji: kunci env/auth/literal pengguna didaftarkan ke
  vault per sesi, tidak dikirim ke provider lain saat fallback, tidak dicetak ke
  ledger/export/telemetry/usage CSV/status/info/TUI event, dan dibersihkan dari
  environment subprocess shell. Key global non-resmi tetap wajib persetujuan host.
- **Sandbox OS dan eksekusi `workflow`**: ditunda pada fase ini. FR-21 (`/mode`)
  dan FR-22 (Workflow Runner + strict validator) sudah tersedia dan diuji
  offline, tetapi mode `workflow` tetap nonaktif/fail-closed sampai sandbox OS
  tersedia; `http_request` dan `transform_json` tetap `not_implemented` tanpa
  sandbox. Tool coding `websearch`/`webfetch` sudah memakai konfirmasi manual,
  allowlist jaringan opsional, dan DNS pinning.
- **FR-23 (v0.6) — Multi-Agent Blackboard & File Mutex Lock** sudah
  diimplementasikan dan diuji offline (blackboard berversi + scrubbing, file
  mutex SHA-256 `BEGIN IMMEDIATE`, worker terisolasi, merge hanya Supervisor
  dengan cek base-hash). Mode `multi-agent` dapat dipilih lewat `/mode`,
  `--mode`, constructor, dan resume. Gate v0.6 live belum dijalankan; bukti
  offline mencakup paralel tanpa konflik dan pelaporan biaya token per tugas.
  Fitur `v0.5` yang sudah dikerjakan: konfigurasi/provider/onboarding (`A`:
  `/connect`, model fetch + pemilihan, persistensi `/model`/`/planner`/
  `/executor`, live reload sesi berjalan, migrasi legacy `.bak`, config global,
  error terminal/401, keamanan host/HTTP/biaya kecil), **FR-21/FR-22** (`/mode`,
  mode switch `mode_switch`, Workflow Runner + strict validator fail-closed), serta
  **Delta Cockpit TUI Tahap A + B + C** (termasuk modal model `/connect`).
- Auto-learnings mengevict rule berdasarkan umur inactivity **dan** perubahan
  versi dependency (`dep_constraint`, mis. `httpx>=0.27`) lewat
  `evict_changed_dependencies`.
- Provider/preset multi-provider diuji dengan mock transport; pengujian live
  memakai API key asli tiap provider belum dilakukan. Tier `worker_free` sudah
  diuji offline untuk normalisasi `cached_tokens` dan laporan usage.
- Gate benchmark live `v0.1`–`v0.6` belum tercatat lolos; benchmark mock selalu
  `gate_valid=false`. Matriks Gate v0.4 A–D (120 run) dan helper bukti handoff /
  usage report sudah diuji lewat data live-semu offline.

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

Benchmark default menjalankan matriks **10 run × 4 skenario × 3 harness = 120 run**:
Skenario A (bug fix satu file), B (refactor lintas file 3–5 file), C (debugging
log kegagalan >500 baris), dan D (handoff lintas sesi: fase 1 memperbaiki
pricing, `/handoff`, sesi baru melanjutkan shipping dari `AGENTS_CHECKPOINT.md`
dan `AGENT_LEARNINGS.md`) pada DeltaHarness, OpenCode `2.6.4` polos
(`@opencode/cli@2.6.4`), serta OpenCode `2.6.4` + plugin
`@tarquinen/opencode-dcp@3.2.2`. Setiap run live mendapat repo fixture terisolasi,
menjalankan harness nyata ke 9Router, lalu mengeksekusi suite `pytest` asli repo
tersebut untuk menentukan `task_pass_rate` (`pass_rate_source=real_pytest`).
Skenario D Delta memakai `benchmarks/scenario_d_driver.py` (dua sesi + `/handoff`
via `worker_free`); baris Delta D mencatat `handoff_checked` (checkpoint 5 blok)
dan `usage_report_matches_telemetry` (laporan FR-14 == telemetri mentah).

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

Gate v0.1 hanya sah untuk matriks live lengkap 10×3×3 (A–C) dengan semua baris
mengeksekusi pytest asli. Kriteria: penurunan biaya input efektif `E` Skenario C
DeltaHarness vs OpenCode polos minimal **30%** pada rasio terverifikasi dan kedua
rasio acuan (`0.1`/`0.25`), jumlah kegagalan task DeltaHarness maksimal 1 lebih
banyak dari OpenCode polos per 30 run, serta hasil OpenCode + DCP wajib dilaporkan
(`opencode_dcp_comparison`). Gate v0.4 memakai matriks live lengkap 10×4×3
(A–D, 120 run) dan menambah kriteria *Task Pass Rate* A–D (termasuk Skenario D
Delta dengan bukti checkpoint handoff) serta laporan usage Delta sama dengan
telemetri mentah. Laporan JSON + CSV memuat `gate_version`, `gate_versions`
(v0.1 untuk A–C dan v0.4 untuk A–D bila tersedia), `gate_valid`, `gate_passed`,
`gate_blockers`, agregat per harness/skenario/sel, dan field biaya efektif `E`
tiap run. Gate v0.1 pada laporan A–C tetap dihitung seperti sebelumnya; laporan
A–D default dievaluasi sebagai Gate v0.4.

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

Smoke test live Windows untuk 1 run/sel (4 skenario × 3 harness = 12 run; bukan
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
  `y`/`yes` (termasuk EOF / non-interaktif) dianggap ditolak. Mode `workflow`
  tetap nonaktif sampai sandbox OS dan allowlist jaringan tersedia.
- Environment subprocess dibersihkan: `NINE_ROUTER_API_KEY` dan variabel sensitif
  lain tidak diwariskan; `PYTHONUTF8=1` dipaksa.
- `harness.config.json`/`harness.config.jsonc` dan `.delta_harness/**` tidak
  pernah bisa ditulis tool. Bacaan tool juga menolak `auth.json` dan config yang
  berisi API key literal (`auth_store`/`config_contains_key`), termasuk pada
  backend `rg` maupun fallback Python. Path terproteksi (`AGENTS.md`,
  `SECURITY.md`, `.git/**`, file CI, `package.json`, `pyproject.toml`, dll.)
  butuh konfirmasi manual.
- **Key provider (BYOK Isolation)**: `auth.json` global hanya-baca-pengguna
  (best-effort) dan terikat `base_url`; key env/auth/literal milik pengguna
  didaftarkan ke vault per sesi, tidak pernah dikirim ke provider lain saat
  fallback, tidak masuk prompt/SQLite/export/log/telemetry/usage CSV/TUI event,
  dan dibersihkan dari environment subprocess shell. Tidak ada fallback key
  bersama/bundled; host non-resmi tetap wajib persetujuan manual.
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
| `src/delta_harness/config.py` | Resolusi config JSONC satu sumber (proyek → global → package), validasi, preferensi TUI |
| `src/delta_harness/providers.py` | Preset & resolver multi-provider, binding, `{env:}`/`{auth:}` ref, validasi |
| `src/delta_harness/auth.py` | Auth store privat `auth.json`, binding `base_url`, persetujuan host, peringatan key literal |
| `src/delta_harness/router.py` | Adapter 9Router + provider OpenAI-compatible/Anthropic native: streaming/SSE, retry/fallback, normalisasi usage, redaksi error, telemetri FR-05 |
| `src/delta_harness/usage.py` | Laporan usage 1/7/14/30 hari, estimasi biaya & kurs, teks/CSV (FR-14) |
| `src/delta_harness/modes.py` | FR-21: katalog mode eksekusi, toolset terisolasi per mode, prompt mode |
| `src/delta_harness/cache_ttl.py` | Kebijakan cache TTL Anthropic/OpenAI-compatible + hitung mundur sampai cache miss |
| `src/delta_harness/workflow.py` | FR-22: status runtime fail-closed, strict JSON parser/schema validator, WorkflowRunner |
| `src/delta_harness/awareness.py` | `/context`, PreSendEstimator, CacheBreakAlarm, budget warning, TaskTokenSummary (FR-16..20) |
| `src/delta_harness/ledger/` | Skema + helper SQLite (`ledger.db`, `global_usage.db`), kapsul 3-layer, epoch flush, File Ledger |
| `src/delta_harness/compiler/` | Local Token Vault, Tier 0 pre-compiler, `repo_map` L0, `jit_rules`, helper ignore/glob |
| `src/delta_harness/tools/` | `path_guard`, `receipts`, `files`, `shell`, `schemas`, `ast_zoom`, `read_zoom`, `patch_symbol`, `ripgrep`, `workspace`, `web` |
| `src/delta_harness/guard.py` | FR-11: budget, loop guard, pagar konteks, normalisasi error |
| `src/delta_harness/cli.py` | CLI/TUI single-lane, resume sesi, Meter Token, `/usage`, `/context`, export |
| `src/delta_harness/tui/` | Delta Cockpit Textual opsional: events, adapter, reducer, palette, render, keymap, search, app (Tahap A + B + C) |
| `benchmarks/bench_ab.py` | Benchmark A/B/C (mock & live) |
| `benchmarks/bench_compare.py` | Benchmark 3-harness × 4 skenario A–D (mock & live, Gate v0.1/v0.4, Skenario D handoff) |
| `benchmarks/compare_*.py` | Fixture + pytest asli, adapter/provisioning OpenCode 2.6.4/DCP 3.2.2, agregasi & Gate |
