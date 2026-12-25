# scTidy logo

Hex-sticker identity for scTidy (v9 design, P1 palette).

## Design

- **Badge**: sharp-cornered pointy-top hexagon, black with a thin light rim.
- **Emblem**: two interlocked rounded hexagon rings (chain-link), each split
  vertically into two colours — left ring Python (blue `#3F8FD6` | yellow
  `#FFD23F`), right ring R (grey `#C9CFD8` | blue `#2E63E6`).
- **Wordmark**: `scTidy` (DejaVu Sans Bold) in white, dark ink `#14171C` on
  light backgrounds; the i-dot is an aqua circle `#45E0CE` (a single cell).
- Emblem and wordmark form one group, centred in the hexagon.
- Text is converted to outlines (`svg.fonttype = "path"`), so the SVGs carry
  no font dependency.

## Files

| File | Use |
|---|---|
| `sctidy_hex.svg` / `.png` | Hex sticker / avatar (main mark) |
| `sctidy_horizontal.svg` / `.png` | Horizontal lockup on light backgrounds |
| `sctidy_horizontal_dark.svg` / `.png` | Horizontal lockup on dark backgrounds (transparent bg) |
| `sctidy_wordmark.svg` / `.png` | Wordmark only, no badge |
| `sctidy_mark.svg` / `.png` | Badge only, emblem |
| `sctidy_mark_small.svg` / `.png` | Simplified badge for small sizes (thicker rings, no rim) |
| `sctidy_favicon_{32,64,128,256,512}.png` | Favicon / app-icon sizes from the simplified mark |
| `preview_sheet.png` | Contact sheet of all variants |
| `build_logo.py` | Rebuilds every file (`python3 build_logo.py`; matplotlib + Pillow) |

PNG exports are 300 dpi with transparent background (except `preview_sheet.png`).

## Palette

| Role | Hex |
|---|---|
| Python blue (left ring, left half) | `#3F8FD6` |
| Python yellow (left ring, right half) | `#FFD23F` |
| R grey (right ring, left half) | `#C9CFD8` |
| R blue (right ring, right half) | `#2E63E6` |
| Accent (i-dot) | `#45E0CE` |
| Wordmark on light backgrounds | `#14171C` |
| Badge | `#000000` |
