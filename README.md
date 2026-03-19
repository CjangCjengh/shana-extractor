# Shakugan no Shana (PS2) — Asset Extractor

Extracts background CGs, character sprites, voice audio, and script data from the PS2 game:

> **灼眼のシャナ** (Shakugan no Shana)

## What This Does

```
Game ISO (extracted)
  DATA/
    ├─ BK.AFS  → 212 background CGs (640×448, 8bpp indexed + LZSS compression)
    ├─ BU.AFS  → 88 character bust/face images
    ├─ SP.AFS  → 81 character full-body sprites
    ├─ PT.AFS  → 44 portrait/thumbnail images
    ├─ VO.AFS  → 4166 voice lines (CRI ADX audio)
    ├─ SC.AFS  → 8 chapter script files (custom bytecode)
    ├─ MV.AFS  → movie-related assets
    ├─ SE.ACX  → sound effects (CRI ACX container)
    ├─ LT.BIN  → font glyphs (3512 glyphs, 2bpp 24×24, 144 bytes each)
    ├─ FC.BIN  → font color/attribute table
    ├─ PR.BIN  → compressed image data
    └─ *.SFD   → FMV cutscenes (CRI Sofdec video)
```

**Output:**

```
output/
  ├─ background/       # Background CGs (.png, 640×448)
  │   ├─ AE_000.png
  │   ├─ AE_001.png
  │   └─ ...
  ├─ bust/             # Character face/bust images (.png)
  │   ├─ BU_SHN_00_A0.png
  │   └─ ...
  ├─ sprite/           # Character full-body sprites (.png)
  │   ├─ SP_SHN_00_A0.png
  │   └─ ...
  ├─ portrait/         # Portrait/thumbnail images (.png)
  ├─ voice/            # Voice audio (.wav, decrypted ADX → PCM)
  │   ├─ 01_0001.wav     # Chapter dialogue lines (XX_NNNN)
  │   ├─ BTL_SHN_000.wav # Battle voice lines
  │   ├─ shana_nse000b.wav # Character-specific lines
  │   ├─ syam_00d.wav    # BGM tracks
  │   └─ ...
  ├─ scn/              # Dialogue scripts with voice mapping (UTF-8)
  │   ├─ 01.txt        # voice_id|speaker|text (per chapter)
  │   ├─ 02.txt
  │   └─ ...
  ├─ script/           # Script bytecode files (.obj, raw)
  │   ├─ 01.obj
  │   └─ ...
  └─ text/             # Decoded dialogue text (UTF-8, legacy format)
      ├─ 01.txt        # [Speaker]\n  Dialogue line\n
      ├─ 02.txt
      └─ ...
```

## Requirements

```bash
pip install numpy Pillow tqdm
```

- **Python 3.8+**
- `numpy` + `Pillow` — image decoding
- `tqdm` — progress bars
- **ffmpeg** — ADX → WAV audio conversion (must be on PATH)

## Usage

### Extract from an already-extracted ISO

```bash
python scripts/extract.py --data-dir "path/to/extracted_iso/DATA" --output ./output
```

Options:
| Flag | Description |
|------|-------------|
| `--data-dir` | Path to the extracted ISO DATA directory (required) |
| `--output` | Output directory (default: `./output`) |
| `--types` | Resource types to extract: `bk bu sp pt vo sc` (default: all) |
| `--keep-adx` | Keep raw ADX audio instead of converting to WAV |

Examples:
```bash
# Extract only background CGs:
python scripts/extract.py --data-dir ./DATA --output ./output --types bk

# Extract everything except voice (faster):
python scripts/extract.py --data-dir ./DATA --output ./output --types bk bu sp pt sc

# Extract voice but keep ADX format:
python scripts/extract.py --data-dir ./DATA --output ./output --types vo --keep-adx

# Extract dialogue scripts (scn/*.txt) + voice audio:
python scripts/extract.py --data-dir ./DATA --output ./output --types scn
```

## Reverse Engineering Notes

### Image Format (.obj files in BK/BU/SP/PT AFS containers)

All image assets share the same format: **8bpp indexed color with LZSS-compressed stripes**.

```
[0x0000 – 0x03FF]  256-color palette (4 bytes per entry: R, G, B, A)
                    A is PS2 format (0–128), scaled to 0–255 on decode.
                    Palette uses PS2 CLUT swizzle: entries 8–15 ↔ 16–23
                    are swapped within each 32-entry block.

[0x0400 – 0x17FF]  Padding (all zeros)

[0x1800]           Stripe descriptor header:
                    u32  num_stripes     (typically 7 for 640×448 images)
                    u32  header_size     (0x30 = 48 bytes)
                    u32× stripe_offsets  (num_stripes entries)
                    ⚠️ Offsets are relative to 0x1800, NOT 0x1830!

[stripe data]      Each stripe:
                    u32  decompressed_size  (typically 0xA000 = 40960)
                    ...  LZSS compressed pixel data
                    Each stripe decompresses to width × 64 = 40960 bytes
                    (640 pixels × 64 rows for backgrounds)
```

**Key gotcha**: The stripe offset table values are relative to the stripe header start (`0x1800`), not the data area start (`0x1830`). Getting this wrong shifts all stripes by 48 bytes, causing severe data corruption in stripes 1–6 while stripe 0 appears correct.

### LZSS Compression

Standard LZSS with a 4096-byte ring buffer:

- Flag byte: 8 bits, LSB first. `1` = literal, `0` = back-reference.
- Literal: 1 byte copied directly.
- Reference: 2 bytes → `offset = ((b1 & 0xF0) << 4) | b0`, `length = (b1 & 0x0F) + 3`.
- Ring buffer initialized to all zeros, write position starts at `0xFEE`.
- Each stripe is independently compressed (no ring buffer carry between stripes).

### AFS Container (CRI Middleware)

```
[0x00]  "AFS\x00"       (4 bytes, magic)
[0x04]  num_files        (uint32 LE)
[0x08]  entry_table      (num_files × 8 bytes: offset + size, both uint32 LE)
[...]   file data        (aligned to 0x800-byte boundaries)
[end]   filename table   (48 bytes per entry: 32-byte name + 16-byte timestamp)
```

### Voice Audio (CRI ADX) — Encrypted (Type 8) ✅

VO.AFS contains 4166 audio files in CRI ADX format, **encrypted with ADX Type 8** (XOR on block scale fields).

**Decryption** uses a Linear Congruential Generator (LCG) derived from the keystring `"FUZETSU"` (封絶):

```
Algorithm:  XOR each block's 2-byte scale field with LCG output
LCG params: start=0x5FC5, mult=0x63D9, inc=0x599F
LCG step:   xor = (xor * mult + inc) & 0x7FFF
Detection:  ADX header byte [19] (flags) == 8 → encrypted
After decrypt: set flags byte to 0
```

The extractor automatically detects and decrypts Type 8 ADX before converting to WAV via ffmpeg.

**Audio formats in VO.AFS:**

| Type | Format | Example |
|------|--------|---------|
| Chapter dialogue | 48000 Hz, mono, ADPCM | `01_0001.adx` (0.6–16s each) |
| Battle voices | 48000 Hz, mono, ADPCM | `BTL_SHN_000.adx` (0.6–6s each) |
| Character-specific | 48000 Hz, mono, ADPCM | `shana_nse000b.adx` (0.7–30s) |
| BGM tracks | 48000 Hz, stereo, ADPCM | `syam_00d.adx` (1–3min each) |

**Voice file prefixes** (4166 total files):

| Prefix | Description | Count |
|--------|-------------|-------|
| 01–08 | Chapter dialogue (by chapter number) | 3887 |
| BTL | Battle voice lines (BTL_SHN = シャナ) | 200 |
| shana | シャナ character-specific (nse=normal, nseXXXb) | 47 |
| Shana | シャナ special/event scenes (ese=event, eseXXX) | 10 |
| syam | BGM tracks | 21 |
| sse | Sound effects | 1 |

### Font Format (LT.BIN) — Fully Decoded ✅

The font bitmap stores 3512 glyphs in **2bpp (4 shades of gray) 24×24 pixel** format:

```
Total size: 505,856 bytes = 3512 glyphs × 144 bytes + 128 bytes padding
Each glyph: 24 × 24 pixels × 2bpp = 144 bytes (24 pixels × 2 bits = 6 bytes/row × 24 rows)
Pixel order: MSB first, 2 bits per pixel (0=transparent, 1-3=gray shades)
```

**Glyph-to-Character Mapping** (Modified Shift-JIS order):

The game skips certain SJIS entries, creating page-dependent offsets:

| Glyph Range | SJIS Page | Offset | Notes |
|-------------|-----------|--------|-------|
| 0 – 146 | 0x81 (symbols/punctuation) | +0 | Direct mapping |
| 147 – 490 | 0x82 – 0x84 (kana, digits, Greek/Cyrillic) | +1 | Skips `０` (sjis[147]) |
| 491 – 3511 | 0x88 – 0xEE (JIS Level 1+2 kanji) | +33 | Skips 32 box-drawing chars (sjis[492–523]) |

### Script Bytecode Format (SC.AFS) — Text Decoding Complete ✅

Script `.obj` files use a custom bytecode VM with **signed 16-bit LE (s16)** values:

```
Control codes (negative values):
  -1  (0xFFFF)  End of name block
  -2  (0xFFFE)  End of dialogue line / display-and-wait
  -5, -8        Scene/transition control
  -16 (0xFFF0)  Speaker change marker
  -18, -24      Other control codes

Speaker name block (triggered by -16):
  [-16] [expression_id] [name_glyph₁] [name_glyph₂] ... [-1]
  The first glyph after -16 is an expression/pose code (not displayed).
  Remaining glyphs are the character name.

Dialogue text line:
  [glyph₁] [glyph₂] ... [-2]
  Positive values (0–3500) are glyph indices into LT.BIN font.
  -2 terminates the line and triggers text display.

Choice/branch text:
  Same format as dialogue, appears after branch control codes.

Ruby (furigana) annotation:
  [-124] [prefix_id] [base_glyph₁] [base_glyph₂] ... [-123]
  -124 (0xFF84) marks the start of a ruby annotation block.
  -123 (0xFF85) marks the end.
  The first value after -124 is a lookup index (0–52) for the
  reading text (e.g. 紅世 → ぐぜ).
  41 unique ruby entries across all 8 chapters, all are
  series-specific terminology (紅世の徒, 零時迷子, etc.).
  The extractor strips the prefix_id and keeps only the base text.
```

**Decoded dialogue statistics:**

| Chapter | Dialogues |
|---------|----------|
| 01 | 592 |
| 02 | 703 |
| 03 | 986 |
| 04 | 770 |
| 05 | 673 |
| 06 | 927 |
| 07 | 659 |
| 08 | 1058 |
| **Total** | **6368** |

**SCN output format** (`scn/*.txt`):

Each line follows the format: `voice_id|speaker|text`

- `voice_id`: filename of the corresponding voice audio (e.g. `01_0001`), or `null` if no voice
- `speaker`: character name in Japanese (e.g. `シャナ`, `坂井悠二`)
- `text`: dialogue text with ruby annotations stripped

Example:
```
01_0001|シャナ|もう、何してるの？
null|坂井悠二|つ、つ…い、今、本気でやってなかった？
01_0003|シャナ|そんなわけないでしょ。
```
## Status

| Resource | Status | Count |
|----------|--------|-------|
| Background CGs (BK) | ✅ Fully decoded | 212 images |
| Bust images (BU) | ✅ Fully decoded | 88 images |
| Sprites (SP) | ✅ Fully decoded | 81 images |
| Portraits (PT) | ⚠️ Partial (12/44, some use different formats) | 12/44 images |
| Voice audio (VO) | ✅ ADX Type 8 decrypted + WAV conversion | 4166 files (3887 dialogue + 200 battle + 58 character + 21 BGM) |
| Script text (SC) | ✅ Dialogue + voice mapping + ruby stripped | 8 chapters, 6368 dialogues |
| Font (LT.BIN) | ✅ 2bpp 24×24, 3512 glyphs, SJIS mapping resolved | 3512 glyphs |
| Sound effects (SE) | ⬜ Not yet implemented | — |
| Movies (SFD) | ⬜ Standard Sofdec, use ffmpeg directly | — |

## License

This tool is for personal/research use with legally obtained game copies.
