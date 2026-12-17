# mjxl

Motion JPEG XL: independently coded [o3-jxl](third_party/o3-jxl) stills in a
timed sample stream (`.mjxl`). It is the MJPEG / Motion JPEG 2000 contract
(every frame is a keyframe) with JPEG XL as the still codec.

See [DESIGN.md](DESIGN.md) for the container investigation and
[PERF.md](PERF.md) for measurements.

## Build

Nightly Rust (`portable_simd`, pinned in `rust-toolchain.toml`).

```bash
cargo build --release
```

`jxl-oxide` is a git dependency; `.cargo/config.toml` fetches it without
submodules.

## Encode / decode

```bash
# Y4M -> .mjxl. Skip/dirty-rect is on by default.
# -m vardct (default, JPEG-like) or -m modular (YCoCg-R + Gradient).
cargo run --release -- encode -d 1.0 -m vardct clip.y4m vd.mjxl
cargo run --release -- encode -d 1.0 -m modular --progressive clip.y4m mod.mjxl
cargo run --release -- encode --intra -d 1.0 clip.y4m intra.mjxl

# Back to 4:4:4 Y4M. --prefix 0.25 renders a progressive prefix.
cargo run --release -- decode out.mjxl out.y4m
cargo run --release -- decode --prefix 0.25 mod.mjxl preview.y4m

cargo run --release -- levels clip.y4m
cargo run --release -- info out.mjxl
```

`--backend auto|cpu|gpu` selects the compute device for dirty-tile search,
rectangle paste and the frequency passes (`auto` is the default). Entropy
coding stays in `o3-jxl` on the CPU: there is no standardized JPEG XL profile
for video codecs, so the GPU path is compute only (Vulkan first, then DX12 or
Metal).

Each sample is a complete `.jxl`; `djxl` on a dumped frame should work.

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

## Compare / verify

`compare` needs `ffmpeg` on `PATH`; stills versus libjxl also need `cjxl` and
`djxl`.

```bash
cargo run --release -- stills photo.png -d 1 -e 7
cargo run --release -- compare clip.y4m -d 1 -e 7 --mjpeg-q 3 --j2k-q 5
cargo run --release -- verify clip.y4m -m modular -d 1
```

`-e` is 1..=10, the same scale as `cjxl -e`. The default is 2.

## Quality of life

- `mjxl completions bash|zsh|fish|powershell|elvish` prints a completion script.
- `--json` makes `compare`, `bench`, `stills` and `info` emit one object.
- `compare`/`stills` clean up their temporary work directory; pass
  `--work-dir` (or `compare --keep-work-dir`) to control it.
- Identical consecutive frames are emitted as patch frames that copy the
  previous reference canvas instead of re-encoding it.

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

## Layout

```
src/            container, temporal, still, decode, gpu (wgpu compute), compare
src/shaders/    WGSL kernels for dirty-tile search, DCT and paste
third_party/    vendored o3-jxl still codec and jxl-vardct
tools/          mjpeg-player.ps1
```
