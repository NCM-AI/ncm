# Cache-fast 2-minute startup (Zillion 4090)

Goal: time from GPU sandbox creation to the **first training step** <= 2 minutes,
both when the cache is built on cheap CPU and when consumed on a GPU sandbox
(8 vCPU / 32 GiB / 80 GiB local disk, RTX 4090). Future dataset (~1.5M rows /
~57 GB) must also work.

## TL;DR / recommended design

**Primary recommendation: lazy streaming memmap cache + pure-HTTP parallel
download (`cloud/quad_cache_fast.py`).** Training starts after the first
~2048 rows (2 parts, ~121 MB, **6.8 s measured**), while a background process
writes the rest of the preallocated memmap directly from HF parallel Range
requests (no temp files, no HF hub, no pip dependency). The patched trainer
(`exp/exp22_train_xattn_aligned_400m.py`) only reads blocks completely inside
`ready_rows` until the cache is done, then switches seamlessly to the normal
full-dataset block permutation. Full 584,766-row / 22.36 GB general cache was
built in **174.5 s (128 MB/s measured)** on a CPU sandbox; the old 125k cache
in **76.1 s** vs the previous 128 s. This works for 57 GB / 1.5M rows and works
on any node with no persistent storage.

**Optional persistence wins (once available):**
- **Zillion Volume** on a GPU node: fully preloaded cache + resume ckpt + deps
  (and optionally inductor cache) across GPU sandboxes on that node. Caveat:
  volumes are **node-local** and **cannot be attached to CPU-only sandboxes**,
  so a CPU-built cache cannot be placed into a Zillion volume without a GPU
  sandbox filling it once (now ~3 min in background with fast builder, or
  after first slice while training). Volume storage is billed per provisioned
  GB-seconds per OpenAPI (docs say stored data free during public beta; no
  price exposed in API — confirm portal).
- **Committed image** (`POST /sandboxes/{id}/commit`): captures deps + code +
  cache + `/tmp/work/inductor_cache` (up to 32 GiB changed files). Current
  22.4 GB general cache fits (estimate, not tested at that size); future 57 GB
  does not. Use an image when you want zero network on boot and want compile
  cache preserved. Image commit/boot timing at 64 MB measured (below), 22 GB
  boot pull not measured.

**Compile caveat (important for the literal <=2min first step):** the previous
4090 bench measured `--compile default` warmup = **187.8 s** (see
`docs/PLAN-ZILLION.md`), which alone exceeds 2 min. The new GPU driver defaults
to `--compile off` so the first training step fits <=2 min; use
`--compile default` for long runs, or persist `/tmp/work/inductor_cache` in a
committed image/volume to get compiled speed with fast boot. Eager first steps
cost steady-state throughput; measure/choose per run.

## Measured results (real CPU-sandbox runs, 18/12/2026)

All sandboxes were CPU-only Zillion sandboxes, deleted afterwards; no GPU
sandbox was created/modified.

| Measurement | Sandbox | Result |
|---|---|---|
| General full cache: 584,766 rows, 193 parts, **22,355,019,798 B** (codes+toks+toks_s) | `custom-8c-32g`, CPU | **174.5 s** total builder = **128.1 MB/s**; sandbox create 2.40 s; files sizes exact; sample rows 10 and 1610 verified byte-identical to remote HF for codes/tokens/tokens_s |
| First lazy slice (>=2048 rows; 2 parts = 3,174 rows ≈121 MB) | same | **6.83 s** after builder start; probe start -> live meta ready 7.64 s; first 2048-row block read (codes+toks) **0.207 s**; probe start -> first block **7.95 s** |
| General 8-part subset (744,739,149 B) with 16 connections | `custom-8c-16g` | 16.7 s = 44.6 MB/s; first slice 5.76 s; create 2.65 s; probe start -> first block 6.79 s |
| Old cache: 125,198 rows, 246 parts, **2,734,950,310 B** | `custom-8c-16g` | **76.1 s** = 35.9 MB/s (baseline old script was 128 s); first slice **7.48 s**; probe wall incl create+upload 83.5 s |
| Resume checkpoint r005 `diloco/zo400m_s2/r005_avg.pt` **2,132,576,467 B** via parallel ranges (16 conns, pure requests) | `custom-8c-16g` | **15.7 s = 135.4 MB/s**; create -> file ready 20.3 s |
| Commit image (64 MiB file in `/tmp/work/cache`) | `custom-2c-4g` | commit POST 202 in 0.16 s; image `ready` in **21.1 s** (async); create sandbox from `name:v1` **3.0 s** and file persisted; image deleted 204 |
| Volume probe (1 GiB on `gdotrw`) | no GPU | volume create 0.86 s; CPU-only sandbox pinned to `gdotrw` with volume -> **400 `invalid_node`** (“node gdotrw runs only GPU sandboxes”); rejected create transiently left volume attached to a ghost sandbox (409 `volume_in_use` until platform auto-released it; then DELETE 204). No volume left behind. |

Note: throughput depends on concurrency; the full general run used
`--connections 32 --window 12 --chunk-mb 8`, the 8-part test used 16
connections. 32 connections substantially improved sustained rate.

## API findings (Zillion volumes / commit / images / pricing)

Sources: `https://sandbox.zillion.network/openapi.yaml` and docs recipes
(`keep-data-across-sandboxes`, `save-a-sandbox-as-an-image`,
`run-on-a-gpu`, `see-what-it-cost`, `pin-work-to-a-machine`,
`suspend-and-resume`, `fork-a-sandbox`), plus live API probes above.

### Volumes (`/volumes`)
- `POST /volumes` body `{name, size_gb (1..512), node?}` +
  `Idempotency-Key`; returns `volume_id`, `node`, `state`.
  `GET /volumes`, `GET /volumes/{id}`, `DELETE /volumes/{id}`,
  `GET /volumes/{id}/events`.
- Node-local block storage; every sandbox attaching it runs on that node;
  one sandbox at a time; single copy, no backup; DELETE refused while attached.
- GPU flavor advertises `"volumes": true`. OpenAPI: “create the volume on a
  GPU node (`node` on POST /volumes, a node GET /nodes lists with gpus)”.
  **CPU-only sandbox on GPU node is rejected (400 `invalid_node`)** — measured
  — so a CPU-only sandbox cannot populate a GPU-node volume. GPU node volume
  path: create volume on e.g. `gdotrw`, create GPU sandbox pinned to `gdotrw`
  with `volumes:[{volume_id, mount_path:"/data"}]`, build cache there
  (`--out /data/cache`) — or just let lazy builder stream while training —
  and later GPU sandboxes on that node attach `/data` and skip downloads.
  Attachment adds a few seconds to create (no warm-pool reuse).
- Billing: OpenAPI says billed as provisioned GB-seconds from creation until
  deletion whether attached or not; cost recipe says stored data is free
  during public beta and no price/rates are exposed by the API. Confirm in
  portal before keeping large/long-lived volumes.

### Commit/image (`/sandboxes/{id}/commit`, `/images`)
- `POST /sandboxes/{id}/commit {"name","tag"}` -> 202 async; image listed
  immediately `pending`, then `ready`/`failed` via `GET /images`.
- Image is tenant-private; usable as `image_id: "name:tag"`. Captures changed
  filesystem only; separate mounts (e.g. a Volume) are **not** included.
- Limits: >32 GiB changed files (sparse counts full) or >2M files fails;
  upload path also caps 128 layers; catalog names (`default`, `pytorch`, ...)
  reserved. Commit of running sandbox only (not suspended).
- `GET /images` lists catalog + your uploads; `DELETE /images/{name}?tag=v1`
  returns 204, 409 `image_in_use` if a live sandbox boots it.
- Docs explicitly recommend putting model weights and compile caches in an
  image to get fast boots. Image uploads are warmed to nodes best-effort in
  background; large committed image boot/pull timing not measured here.
- `POST /sandboxes/{id}/fork` not usable with GPU/volume/broker; GPU sandboxes
  cannot suspend/pause (`suspend:false`, `idle_action` defaults kill).

### Other Zillion facts checked
- CPU nodes: `hvfvzk`, `lpmhsk`, `qtrnvk`, `wktcrg`; GPU nodes: `gdotrw`,
  `mcmcex`, `vayfie` (8/8/6 rtx-4090 at probe time).
- CPU sandbox create ~2.4-2.7 s (pytorch image works on CPU nodes, has
  python3.12 + numpy 2.5 + requests; lacks curl/wget/huggingface_hub).
- `GET /sandboxes/{id}/files/content?path=...` works for polling live meta
  JSON and reading logs without exec (used by new driver).

## Files created / changed

- **NEW `cloud/quad_cache_fast.py`** — pure `requests` + `numpy` cache builder:
  - lists repo tree via paginated HF API (with sizes) -> row counts inferred
    from `.npy` file sizes (header length = `size % row_bytes`), falling back
    to Range header only if ambiguous; zero pre-download header round-trips;
  - allocates same memmap layout as `quad_bootstrap_cache.py` (`codes_<tag>.npy`,
    `toks_<tag>.npy`, optional `toks_s_<tag>.npy`);
  - resolves part CDN URLs in background in part order, downloads parallel
    HTTP Range chunks straight into the target memmap with `pwrite` (no temp
    part files, no second memcpy), fsyncs before publishing;
  - atomically updates `meta_<tag>.live.json` after each prefix part with
    `ready_rows`/`parts_done`/`status`/timings; writes final `meta_<tag>.json`
    with old-compatible keys at completion;
  - same CLI options as old builder (`--which`, `--out`, `--old-prefixes`,
    `--force`) plus `--connections`, `--window`, `--chunk-mb`, `--limit-parts`.
- **PATCH `exp/exp22_train_xattn_aligned_400m.py`** — backwards-compatible
  lazy cache support. If `meta_<tag>.live.json` is absent: exact old behavior.
  If present: waits only for `ready_rows >= min(total, max(bs, 2048))`; while
  partial, block loader picks only blocks fully inside `ready_rows`; when
  `status == done` it logs `LAZY_CACHE_FULL` and uses the original full-cache
  permutation. If `--data-blocks 0` with partial live cache, forces 2048 to
  avoid random reads into unwritten rows.
- **NEW `cloud/quad_fetch.py`** — pure-requests parallel Range HF file
  downloader (atomic `.tmp`, 404=>exit 42), used to fetch resume/warm ckpt in
  parallel with pip/cache; measured 135 MB/s for 2.13 GB.
- **NEW `cloud/zillion_train_fast.py`** — new GPU driver (does not modify
  `cloud/zillion_train.py` or `cloud/zillion_run.py`): create/attach GPU
  sandbox, upload just `_opt/exp/opt` py + fast cloud scripts, start lazy cache
  builder first, overlap min-deps `pip install huggingface_hub hf_xet
  bitsandbytes` and parallel ckpt fetch, wait first slice, launch patched exp22,
  log timestamps (`create_s`, `bundle_s`, `deps_s`, `first_slice_s`,
  `trainer_launch_s`, warmup/first step log), monitor, upload final ckpt,
  delete sandbox (unless `--keep`); default `--compile off`; supports
  `--recipe general|old`, `--sid` attach, `--image`, `--node`, `--keep`, etc.
- No changes to `cloud/zillion_train.py`, `cloud/zillion_run.py`,
  `cloud/quad_bootstrap_cache.py`.

## Exact commands

### CPU cache build (standalone CPU sandbox or local Linux CPU)
```bash
HF_TOKEN=$HF python -u cloud/quad_cache_fast.py \
  --which general --out cache --connections 32 --window 12 --chunk-mb 8 --force
# old dataset (125k / 2.75 GB):
HF_TOKEN=$HF python -u cloud/quad_cache_fast.py \
  --which old --old-prefixes aligned --out cache --connections 32 --window 12 --force
```
Fast builder writes `cache/meta_general.live.json` immediately and
`cache/meta_general.json` when done. A consumer that only checks
`meta_general.json` (old scripts) will not see a partial cache until done.

### GPU sandbox (recommended <=2 min first step)
```bash
# from repo root, host with cloud/_zillion_token.txt and cloud/_hf_token.txt
python cloud/zillion_train_fast.py run --recipe general \
  --steps 9825 --bs 4 --accum 2 --save-every 300 --max-minutes 330 \
  --compile off
# attach an existing GPU sandbox instead of creating one:
python cloud/zillion_train_fast.py run --recipe general --sid sb-... --compile off
# old 533M recipe:
python cloud/zillion_train_fast.py run --recipe old --steps 300 --max-minutes 30 --compile off
# long run with compile after you accept ~188 s warmup or have persisted inductor cache:
python cloud/zillion_train_fast.py run --recipe general --compile default ... 
```
Driver timing lines report:
- `cache ready rows ... at t=...` (from sandbox create / attach start),
- `ckpt ... ready at t=...`,
- `TRAIN launched at t=...`,
- `WARMUP_DONE ...` / `FIRST_STEP_LOG ...`,
- final `TIMINGS {...}` JSON.

### Volume path (GPU node, optional persistence)
```bash
# 1) create volume on chosen GPU node (pin sandbox to same node)
curl -s -X POST "$API/volumes" -H "Authorization: Bearer $TOK" \
  -H "Idempotency-Key: $(uuidgen)" -H 'Content-Type: application/json' \
  -d '{"name":"ncm-cache","size_gb":40,"node":"gdotrw"}'
# 2) create GPU sandbox pinned there with volume mounted /data
curl -s -X POST "$API/sandboxes" -H "Authorization: Bearer $TOK" \
  -H "Idempotency-Key: $(uuidgen)" -H 'Content-Type: application/json' \
  -d '{"image_id":"pytorch","gpu":"rtx-4090","flavor":"custom-8c-32g","node":"gdotrw",
       "volumes":[{"volume_id":"vol-...","mount_path":"/data"}],
       "max_session_seconds":21600,"idle_timeout_seconds":0,"idle_action":"kill"}'
# 3) inside sandbox, build directly onto volume (or stream lazily during training):
HF_TOKEN=$HF python -u /tmp/work/cloud/quad_cache_fast.py \
  --which general --out /data/cache --connections 32 --window 12
# 4) later GPU sandboxes on gdotrw attach same volume; use --cache-dir /data/cache
#    (for inductor cache persistence, set TORCHINDUCTOR_CACHE_DIR=/data/inductor too)
# cleanup must delete volume (billed until deleted; refused while attached):
curl -s -X DELETE "$API/volumes/vol-..." -H "Authorization: Bearer $TOK"
```
Note: current `zillion_train_fast.py` does not yet wire `--cache-dir`/volume
flags; for volume runs use existing exp22 command with `--cache-dir /data/cache`
and the volume-mounted sandbox, or extend the driver. Lazy streaming needs no
volume and is what the driver uses.

### Commit image path (<=32 GiB current cache; includes compile cache)
```bash
# after setup/cache/optional first compile in a running GPU sandbox:
curl -s -X POST "$API/sandboxes/$SB/commit" -H "Authorization: Bearer $TOK" \
  -H "Idempotency-Key: $(uuidgen)" -H 'Content-Type: application/json' \
  -d '{"name":"ncm-cache-general","tag":"v1"}'
# poll GET /images until status == ready; then boot with image_id ncm-cache-general:v1
python cloud/zillion_train_fast.py run --recipe general --image ncm-cache-general:v1 --compile default
# cleanup (only after sandboxes using it are deleted):
curl -s -X DELETE "$API/images/ncm-cache-general?tag=v1" -H "Authorization: Bearer $TOK"
```
Caveat: current general cache 22.4 GB + repo/deps/inductor cache fits under
32 GiB changed-files cap (estimate), but future 57 GB cannot be an image; use
lazy streaming or a GPU-node volume.

## Expected GPU startup time (honest: measured vs estimated)

Measured building blocks:
- CPU sandbox create: **2.4-2.7 s**; GPU sandbox create was previously
  measured ~4.7 s in `docs/PLAN-ZILLION.md` (not remeasured here, no GPU
  creation allowed).
- Lazy cache first slice: **6.8 s** builder / **7.9 s** probe start to first
  block (CPU sandbox network); full general cache 174.5 s.
- Parallel ckpt download: **15.7 s** for 2.13 GB / 135 MB/s on CPU sandbox;
  4.12 GB `ckpt/xattn_1b_general.pt` estimate ~30 s at that rate (not
  downloaded here; file size confirmed via Range 206).
- Image create test (64 MiB): 3.0 s; commit ready 21.1 s.

Estimated GPU timeline with `cloud/zillion_train_fast.py run --recipe general
--compile off`:
1. create GPU sandbox ~5 s;
2. upload/extract 393 KB bundle ~1-2 s;
3. lazy builder + parallel 4.12 GB ckpt fetch start immediately (cache first
   slice ~5-15 s depending node bandwidth; ckpt ~30 s at 135 MB/s, overlapping);
4. minimal pip (`huggingface_hub`, `hf_xet`, `bitsandbytes`; skips
   transformers) ~25-40 s, overlapping cache/ckpt;
5. trainer launch ~45-60 s after create; exp22 loads memmap instantly, eager
   warmup/model setup ~10-40 s (estimate; not GPU-measured here);
6. **first training step ~60-100 s after creation (estimated, expected <2 min)**
   on a network comparable to the CPU sandbox. If GPU-node HF bandwidth is
   capped near the old 35 MB/s per stream, parallel 16-connection ckpt fetch
   should still help, but the 4.12 GB resume file could become the critical
   path; in that worst case use a committed image/volume containing
   cache+ckpt+deps (or start without resume/from r005 warm) to guarantee <=2min.
7. Full 22.36 GB dataset available in background after ~3 min at measured
   128 MB/s (or ~9-11 min if GPU node sustains only the old 35-41 MB/s
   sequential rate); training never reads unwritten rows. Future 57 GB:
   ~7.5 min at 128 MB/s background, well after first steps; disk 57 GB fits
   80 GiB.

With `--compile default`, add the previously measured **187.8 s** compile
warmup on a cold 4090; persist `/tmp/work/inductor_cache` in an image/volume
to avoid paying it on reused boots (not measured here).

## Honesty / caveats
- Full general/old builds, lazy first-slice + block read, parallel ckpt
  download (r005), small commit/image create, and API node/volume rejection
  are **real measurements** on CPU sandboxes; GPU timing numbers, 4.12 GB ckpt
  fetch, 22 GB image boot, and inductor-cache warm boot are **estimates** from
  those measurements and prior documented GPU probe/bench numbers.
- No GPU sandbox was created or modified; all CPU sandboxes/volumes/images
  created for these tests were deleted (verified: `/volumes` empty, `/images`
  catalog only; the two running GPU sandboxes pre-existed and were untouched).
- Workspace had pre-existing unrelated modified/deleted files; this task only
  added the new files above and patched `exp/exp22_train_xattn_aligned_400m.py`.
