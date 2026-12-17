# mjxl

Motion JPEG XL: independently coded [o3-jxl](third_party/o3-jxl) stills in a
timed sample stream (`.mjxl`). It is the MJPEG / Motion JPEG 2000 contract
(every frame is a keyframe) with JPEG XL as the still codec.

See [DESIGN.md](DESIGN.md) for the container design and [PERF.md](PERF.md) for
measurements.

## Build

Nightly Rust (`portable_simd`, pinned in `rust-toolchain.toml`).

```bash
cargo build --release
```

`jxl-oxide` is a git dependency; `.cargo/config.toml` fetches it without
submodules.

## Commands

```
mjxl [--json] <command> [args]
```

`--json` (global) makes `compare`, `bench`, `stills` and `info` print a single
machine-readable object on stdout.

| command | what it does |
|---|---|
| `encode <in.y4m> [out.mjxl]` | Y4M to `.mjxl` (complete JXL stills or dirty rectangles) |
| `decode <in.mjxl> [out.y4m]` | `.mjxl` back to 4:4:4 Y4M |
| `levels <in.y4m> [dir]` | write DC, low-frequency and full VarDCT passes as Y4M |
| `info <in.mjxl>` | container summary |
| `compare <in.y4m>` | encode with MJPEG, JPEG 2000 and mjxl; print size, time, PSNR |
| `bench <in.y4m>` | in-process median-of-N encode/decode timing |
| `anim <in.y4m> [out.jxl]` | native JXL animation (patches for repeated frames) |
| `verify <in.y4m>` | encode then decode in-process and report round-trip PSNR |
| `stills <in.png>` | still speed, bpp and PSNR versus libjxl |
| `completions <shell>` | print a completion script (bash, zsh, fish, powershell, elvish) |

### Encode / decode

```bash
# Y4M -> .mjxl. Skip/dirty-rect is on by default.
mjxl encode -d 1.0 -m vardct clip.y4m vd.mjxl
mjxl encode -d 1.0 -m modular --progressive clip.y4m mod.mjxl
mjxl encode --intra -d 1.0 clip.y4m intra.mjxl

# Back to 4:4:4 Y4M. --prefix 0.25 renders a progressive prefix.
mjxl decode out.mjxl out.y4m
mjxl decode --prefix 0.25 mod.mjxl preview.y4m

mjxl info out.mjxl
```

`encode` options: `-d/--distance` (Butteraugli distance, `0` = lossless
modular; default 1), `-e/--effort` (1..=10, default 2), `-m/--coding`
(`vardct` or `modular`), `--intra`, `--progressive`, `--closed-loop`, and
`--backend auto|cpu|gpu`.

`decode` options: `--prefix <fraction>` and `--backend`.

`--backend` selects the compute device for dirty-tile search, rectangle paste
and the frequency passes (`auto` by default). Entropy coding stays in
`o3-jxl` on the CPU: JPEG XL has no standardized video profile, so the GPU
path is compute only (Vulkan first, then DX12 or Metal).

Each sample is a complete `.jxl`; `djxl` on a dumped frame should work.

### Compare / bench / verify

`compare` needs `ffmpeg` on `PATH`; `stills` versus libjxl also needs `cjxl`
and `djxl`.

```bash
mjxl stills photo.png -d 1 -e 7
mjxl compare clip.y4m -d 1 -e 7 --mjpeg-q 3 --j2k-q 5
mjxl bench clip.y4m -m modular -e 2 --repeats 9
mjxl verify clip.y4m -m modular -d 1
```

`-e` is 1..=10, the same scale as `cjxl -e`; the default is 2. `compare`
takes `-m both|vardct|modular`, `--work-dir` and `--keep-work-dir`.

## Player / desktop streaming

`tools/mjpeg-player.ps1` wraps `ffplay`/`ffmpeg` for the MJPEG/Matroska path
(Windows, `gdigrab` desktop capture).

```powershell
.\tools\mjpeg-player.ps1 play -File .\test.mkv
.\tools\mjpeg-player.ps1 stream                 # UDP to the local player
.\tools\mjpeg-player.ps1 stream -Seconds 10 -Quality 3
.\tools\mjpeg-player.ps1 bench -Seconds 4
.\tools\mjpeg-player.ps1 stream -Latency ultra
.\tools\mjpeg-player.ps1 stream -FrameDrop
```

Latency modes: `normal` (buffered), `low` (default), `ultra` (zero queue).

## Effort

VarDCT turns tools on in this order; nothing is turned back off, and 7..=10 run
the same tools.

| effort | VarDCT adds |
|---|---|
| 1 | Flat 8x8, flat quant |
| 2 | Coefficient orders (default) |
| 3 | 4x4 and 4x8 / 8x4 search |
| 4 | 16x16 and 8x16 / 16x8 |
| 5 | Gaborish, adaptive quant, chroma-from-luma |
| 6 | Block-context model |
| 7-10 | 32x32 search |

Lossy modular has its own group-size and LZ77 thresholds; lossless modular
adds palette search at 5 and Squeeze at 8.

## Quality of life

- `--json` for scripting (`compare`, `bench`, `stills`, `info`).
- `compare`/`stills` clean up their temporary work directory; use `--work-dir`
  (or `compare --keep-work-dir`) to control it.
- Identical consecutive frames become patch frames that copy the previous
  reference canvas instead of being re-encoded.

## Layout

```
src/            container, temporal, still, decode, gpu (wgpu compute), compare
src/shaders/    WGSL kernels for dirty-tile search, DCT and paste
third_party/    vendored o3-jxl still codec and jxl-vardct
tools/          mjpeg-player.ps1
```
