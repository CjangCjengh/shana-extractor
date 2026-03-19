#!/usr/bin/env python3
"""
Shakugan no Shana (PS2) — Asset Extractor

Extracts background images, character sprites, voice audio, and script data
from the PS2 game "Shakugan no Shana" (灼眼のシャナ).

Supported resources:
  - BK.AFS  → Background CGs (640×448 8bpp indexed, LZSS-compressed stripes)
  - BU.AFS  → Character bust/face images (same format)
  - SP.AFS  → Character full-body sprites (same format)
  - PT.AFS  → Portrait/thumbnail images (same format)
  - VO.AFS  → Voice audio (CRI ADX → WAV via ffmpeg)
  - SC.AFS  → Script bytecode files (extracted as-is for now)
"""

import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


# =============================================================================
# AFS Archive Parser
# =============================================================================

def parse_afs(path: str) -> tuple[int, list[tuple[int, int]], dict[int, str]]:
    """
    Parse a CRI AFS archive.

    Returns:
        (num_files, entries[(offset, size)], filenames{index: name})
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"AFS\x00":
            raise ValueError(f"Not an AFS file: {magic}")

        num_files = struct.unpack("<I", f.read(4))[0]
        entries = []
        for _ in range(num_files):
            offset, size = struct.unpack("<II", f.read(8))
            entries.append((offset, size))

        # Try to read the filename table (48 bytes per entry: 32 name + 16 metadata)
        filenames = {}
        if entries:
            last_offset, last_size = entries[-1]
            tbl_offset = (last_offset + last_size + 0x7FF) & ~0x7FF
            try:
                f.seek(tbl_offset)
                for i in range(num_files):
                    name_data = f.read(32)
                    f.read(16)  # skip timestamp metadata
                    if name_data and name_data[0] != 0:
                        name = name_data.split(b"\x00")[0].decode("ascii", errors="replace")
                        filenames[i] = name
            except Exception:
                pass

    return num_files, entries, filenames


def extract_afs(afs_path: str, out_dir: str, max_files: int = None) -> list[str]:
    """
    Extract all files from an AFS archive.

    Returns:
        List of extracted file paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    num_files, entries, filenames = parse_afs(afs_path)
    count = min(num_files, max_files) if max_files else num_files

    extracted = []
    with open(afs_path, "rb") as f:
        for i in range(count):
            offset, size = entries[i]
            if size == 0:
                continue
            fname = filenames.get(i, f"{i:04d}.bin")
            f.seek(offset)
            data = f.read(size)
            out_path = os.path.join(out_dir, fname)
            with open(out_path, "wb") as wf:
                wf.write(data)
            extracted.append(out_path)

    return extracted


# =============================================================================
# LZSS Decompression
# =============================================================================

def lzss_decompress(src: bytes, decompressed_size: int) -> bytes:
    """
    Standard LZSS decompression with 4096-byte ring buffer.

    Flag byte: each bit (LSB first) indicates literal (1) or reference (0).
    Reference: 2 bytes → offset = ((b1 & 0xF0) << 4) | b0, length = (b1 & 0x0F) + 3.
    Ring buffer initialized to zeros, write position starts at 0xFEE.
    """
    out = bytearray()
    pos = 0
    ring = bytearray(4096)
    ring_pos = 0xFEE

    while pos < len(src) and len(out) < decompressed_size:
        flags = src[pos]
        pos += 1
        for bit in range(8):
            if pos >= len(src) or len(out) >= decompressed_size:
                break
            if flags & (1 << bit):
                # Literal byte
                b = src[pos]
                pos += 1
                out.append(b)
                ring[ring_pos] = b
                ring_pos = (ring_pos + 1) & 0xFFF
            else:
                # Back-reference
                if pos + 1 >= len(src):
                    break
                b0 = src[pos]
                b1 = src[pos + 1]
                pos += 2
                offset = ((b1 & 0xF0) << 4) | b0
                length = (b1 & 0x0F) + 3
                for j in range(length):
                    if len(out) >= decompressed_size:
                        break
                    b = ring[(offset + j) & 0xFFF]
                    out.append(b)
                    ring[ring_pos] = b
                    ring_pos = (ring_pos + 1) & 0xFFF

    return bytes(out[:decompressed_size])


# =============================================================================
# PS2 CLUT (Color Lookup Table) Palette Unswizzle
# =============================================================================

def ps2_unswizzle_clut(palette: list[tuple]) -> list[tuple]:
    """
    Unswizzle PS2 8bpp CLUT palette.

    PS2 GS stores 256-color palettes with indices 8-15 and 16-23 swapped
    (and similarly for every group of 32).
    """
    result = list(palette)
    for base_idx in range(0, 256, 32):
        for j in range(8):
            idx_a = base_idx + 8 + j
            idx_b = base_idx + 16 + j
            result[idx_a], result[idx_b] = palette[idx_b], palette[idx_a]
    return result


# =============================================================================
# .obj Image Decoder (BK / BU / SP / PT)
# =============================================================================

def find_stripe_header(data: bytes) -> int:
    """
    Auto-detect the stripe header position in a .obj image file.

    The stripe header has the pattern:
      u32  num_stripes  (2-20)
      u32  header_size  (aligned to 4, in range 0x10-0x100)
      u32× stripe_offsets  (monotonically increasing)
    And the first stripe offset should point to data starting with a valid
    decompressed_size (common values: 0xA000, 0x10000, etc.)
    """
    VALID_DECOMP_SIZES = {0x2800, 0x5000, 0x8000, 0xA000, 0xC800, 0x10000, 0x14000}

    for offset in range(0x400, min(len(data), 0x40000), 4):
        if offset + 8 > len(data):
            break
        val0 = struct.unpack("<I", data[offset : offset + 4])[0]
        val1 = struct.unpack("<I", data[offset + 4 : offset + 8])[0]

        if not (2 <= val0 <= 20):
            continue
        if not (0x10 <= val1 <= 0x100 and val1 % 4 == 0):
            continue

        # Check that stripe offsets are monotonically increasing
        valid = True
        stripe_offsets = []
        prev = 0
        for i in range(val0):
            pos = offset + 8 + i * 4
            if pos + 4 > len(data):
                valid = False
                break
            off = struct.unpack("<I", data[pos : pos + 4])[0]
            stripe_offsets.append(off)
            if off <= prev:
                valid = False
                break
            prev = off

        if not valid or not stripe_offsets:
            continue

        # Verify: first stripe offset (relative to this header) should point to
        # a u32 that is a known decompressed_size value
        first_abs = offset + stripe_offsets[0]
        if first_abs + 4 <= len(data):
            check = struct.unpack("<I", data[first_abs : first_abs + 4])[0]
            if check in VALID_DECOMP_SIZES:
                return offset

        # Also check stripe 0 data (at header + header_size)
        stripe0_abs = offset + val1
        if stripe0_abs + 4 <= len(data):
            check = struct.unpack("<I", data[stripe0_abs : stripe0_abs + 4])[0]
            if check in VALID_DECOMP_SIZES:
                return offset

    raise ValueError("Could not find stripe header in .obj file")


def _parse_map_header(data: bytes) -> dict | None:
    """
    Parse a MAP tile-map header if present at offset 0x400.

    MAP header format (at 0x400):
      4B   magic "MAP\\x00"
      u16  data_size (bytes of tile coordinate data)
      u16  num_tiles
      u16  tile_w, tile_h  (tile dimensions in pixels)
      u16  grid_cols, grid_rows  (source buffer tile grid)

    Sub-header (at 0x410):
      u32  total_decomp_size
      u16  buffer_stride (unused)
      ...
      u16  output_w  (at +0x0C from 0x410)
      u16  output_h  (at +0x0E from 0x410)

    Tile coordinates (at 0x430):
      num_tiles × (u16 dest_x, u16 dest_y)  — GS VRAM coordinates
      Pixel coords: dest_x_px = dest_x // 16, dest_y_px = dest_y // 8

    Returns dict with parsed info, or None if no MAP header.
    """
    if len(data) < 0x440 or data[0x400:0x404] != b"MAP\x00":
        return None

    return {
        "num_tiles": struct.unpack("<H", data[0x406:0x408])[0],
        "tile_w": struct.unpack("<H", data[0x408:0x40A])[0],
        "tile_h": struct.unpack("<H", data[0x40A:0x40C])[0],
        "grid_cols": struct.unpack("<H", data[0x40C:0x40E])[0],
        "grid_rows": struct.unpack("<H", data[0x40E:0x410])[0],
        "out_w": struct.unpack("<H", data[0x41C:0x41E])[0],
        "out_h": struct.unpack("<H", data[0x41E:0x420])[0],
        "tiles": [
            (
                struct.unpack("<H", data[0x430 + i * 4 : 0x432 + i * 4])[0],
                struct.unpack("<H", data[0x432 + i * 4 : 0x434 + i * 4])[0],
            )
            for i in range(struct.unpack("<H", data[0x406:0x408])[0])
        ],
    }


def decode_obj_image(data: bytes) -> Image.Image:
    """
    Decode a .obj image file from the game.

    File layout (variable offsets, auto-detected):
      [0x0000 - 0x03FF]  256-color RGBA palette (4 bytes per color)
      [0x0400 - 0x17FF]  Optional MAP header (BU/SP) — contains output_w/h
                          and tile coordinates for the game engine's partial
                          rendering; pixel data is still stored linearly.
      [sub_start]        Stripe header:
                           u32  num_stripes
                           u32  header_size
                           u32× stripe_offsets (relative to sub_start)
      [stripe data]      Each stripe: 4-byte decomp_size + LZSS compressed data

    All image types store pixel data as a linear row-major stream.
    Width is determined from MAP header (if present) or auto-detected.
    """
    # --- Parse palette (first 1024 bytes = 256 × RGBA) ---
    palette = []
    for i in range(256):
        r = data[i * 4]
        g = data[i * 4 + 1]
        b = data[i * 4 + 2]
        a = data[i * 4 + 3]
        a_scaled = min(a * 2, 255)  # PS2 alpha: 0-128 → 0-255
        palette.append((r, g, b, a_scaled))

    palette = ps2_unswizzle_clut(palette)
    pal_arr = np.array(palette, dtype=np.uint8)

    # --- Check for MAP tile-map header ---
    map_info = _parse_map_header(data)

    # --- Auto-detect stripe header position ---
    sub_start = find_stripe_header(data)
    num_stripes = struct.unpack("<I", data[sub_start : sub_start + 4])[0]
    header_size = struct.unpack("<I", data[sub_start + 4 : sub_start + 8])[0]

    # Stripe offsets are relative to sub_start (NOT sub_start + header_size)
    offsets = []
    for i in range(num_stripes):
        off = struct.unpack("<I", data[sub_start + 8 + i * 4 : sub_start + 12 + i * 4])[0]
        offsets.append(off)

    # Build absolute stripe start positions
    # Stripe 0 starts right after the header (at sub_start + header_size)
    stripe_starts = [sub_start + header_size]  # stripe 0
    for off in offsets:
        stripe_starts.append(sub_start + off)

    # --- Decompress each stripe ---
    all_pixels = bytearray()
    for i in range(num_stripes):
        start = stripe_starts[i]
        end = stripe_starts[i + 1] if i < num_stripes - 1 else stripe_starts[-1]

        stripe_data = data[start:end]
        if len(stripe_data) < 4:
            break

        decomp_size = struct.unpack("<I", stripe_data[:4])[0]
        compressed = stripe_data[4:]
        result = lzss_decompress(compressed, decomp_size)
        all_pixels.extend(result)

    total_bytes = len(all_pixels)

    # --- Determine image dimensions ---
    # MAP header (BU/SP) contains authoritative output dimensions.
    # Pixel data is stored as a linear row-major stream; the MAP tile
    # coordinates are used only by the game engine for partial rendering.
    if map_info is not None:
        width = map_info["out_w"]
        height = map_info["out_h"]
    else:
        # Auto-detect from total pixel count.
        # Order: 640 (BK), then narrower widths (PT → 256).
        width, height = None, None
        for w in [640, 480, 320, 256, 384, 128]:
            if total_bytes % w == 0:
                h = total_bytes // w
                if 64 <= h <= 8192:
                    width, height = w, h
                    break

    if width is None:
        width = 640
        height = (total_bytes + width - 1) // width
        all_pixels.extend(b"\x00" * (width * height - total_bytes))

    total_pixels = width * height
    if len(all_pixels) < total_pixels:
        all_pixels.extend(b"\x00" * (total_pixels - len(all_pixels)))

    indices = np.frombuffer(bytes(all_pixels[:total_pixels]), dtype=np.uint8).reshape(
        height, width
    )
    rgba = pal_arr[indices]

    return Image.fromarray(rgba, "RGBA")


# =============================================================================
# Voice Extraction (ADX → WAV)
# =============================================================================

def decrypt_adx(data: bytearray, xor_start: int = 0x5FC5,
                xor_mult: int = 0x63D9, xor_inc: int = 0x599F) -> bytearray:
    """
    解密 CRI ADX Type 8 加密的音频数据（就地修改）。

    灼眼的夏娜 (PS2) 使用 keystring "FUZETSU"（封絶）对 ADX 进行加密，
    加密方式为对每个 block 的 scale 字段（前2字节）与线性同余生成器(LCG)
    产生的伪随机数进行 XOR。

    Args:
        data: ADX 文件的完整二进制数据（bytearray，会被就地修改）
        xor_start: LCG 初始值 (0x5FC5)
        xor_mult: LCG 乘数 (0x63D9)
        xor_inc: LCG 增量 (0x599F)

    Returns:
        解密后的数据（同一个 bytearray 对象）
    """
    # 检查 ADX magic
    if len(data) < 20 or struct.unpack('>H', data[0:2])[0] != 0x8000:
        return data

    block_size = data[5]  # 通常为 18
    flags = data[19]

    # flags=8 表示 type 8 加密
    if flags != 8:
        return data

    # 找到 "(c)CRI" 标记，数据区紧跟其后
    cri_offset = None
    for i in range(len(data) - 6):
        if data[i:i + 6] == b'(c)CRI':
            cri_offset = i
            break
    if cri_offset is None:
        return data

    data_offset = cri_offset + 6
    file_size = len(data)

    # 对每个 block 的 scale 字段进行 XOR 解密
    xor = xor_start
    pos = data_offset
    while pos + block_size <= file_size:
        # EOF 标记: 0x8001
        if data[pos] == 0x80 and data[pos + 1] == 0x01:
            break
        # 解密 scale（前2字节）
        scale = struct.unpack('>H', data[pos:pos + 2])[0]
        struct.pack_into('>H', data, pos, scale ^ xor)
        # LCG 推进
        xor = (xor * xor_mult + xor_inc) & 0x7FFF
        pos += block_size

    # 清除加密标志
    data[19] = 0
    return data


def convert_adx_to_wav(adx_path: str, wav_path: str) -> bool:
    """
    将 CRI ADX 音频文件转换为 WAV 格式。

    自动检测并解密 ADX Type 8 加密（灼眼的夏娜使用 "FUZETSU" 密钥），
    然后通过 ffmpeg 转换为 PCM WAV。
    """
    try:
        # 读取 ADX 文件，检测并解密
        with open(adx_path, 'rb') as f:
            data = bytearray(f.read())

        if len(data) >= 20 and data[19] == 8:
            # 加密的 ADX，先解密再转换
            decrypt_adx(data)
            dec_path = adx_path + '.dec'
            with open(dec_path, 'wb') as f:
                f.write(data)
            input_path = dec_path
        else:
            input_path = adx_path

        result = subprocess.run(
            ["ffmpeg", "-y", "-i", input_path, "-acodec", "pcm_s16le", wav_path],
            capture_output=True,
            timeout=60,
        )

        # 清理临时解密文件
        if input_path != adx_path and os.path.exists(input_path):
            os.remove(input_path)

        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


# =============================================================================
# Script Text Decoder (SC.AFS)
# =============================================================================

def build_sjis_table() -> list[str]:
    """
    Build an ordered table of all valid double-byte Shift-JIS characters.

    Enumerates all valid (high_byte, low_byte) pairs in Shift-JIS order,
    skipping the half-width katakana range (0xA0-0xDF).
    Returns a list of characters indexed by their sequential position.
    """
    chars = []
    for hi in range(0x81, 0x100):
        if 0xA0 <= hi <= 0xDF:
            continue  # 半角假名区域
        if hi >= 0xF0:
            continue
        for lo in range(0x40, 0xFD):
            if lo == 0x7F:
                continue
            try:
                ch = bytes([hi, lo]).decode("shift_jis")
                chars.append(ch)
            except (UnicodeDecodeError, ValueError):
                pass
    return chars


# 全局 SJIS 字符表（延迟初始化）
_SJIS_TABLE = None


def _get_sjis_table() -> list[str]:
    global _SJIS_TABLE
    if _SJIS_TABLE is None:
        _SJIS_TABLE = build_sjis_table()
    return _SJIS_TABLE


def glyph_to_char(val: int) -> str:
    """
    Convert a glyph index to its corresponding character.

    The game's font (LT.BIN) stores glyphs in a modified Shift-JIS order.
    Some SJIS entries are skipped, creating page-dependent offsets:
      - Page 0x81 (glyph 0-146):      direct mapping, offset = 0
      - Page 0x82-0x84 (glyph 147-490): offset = +1 (skips sjis[147] = '０')
      - Page 0x88+ (glyph 491+):      offset = +33
        (Skips sjis[492..523] = 32 box-drawing chars from 0x84 page tail)
    """
    table = _get_sjis_table()
    if val < 0:
        return ""
    if val <= 146:
        idx = val
    elif val <= 490:
        idx = val + 1
    else:
        idx = val + 33
    if 0 <= idx < len(table):
        return table[idx]
    return f"[{val}]"


def decode_script_text(data: bytes) -> list[dict]:
    """
    Decode dialogue text from a script .obj bytecode file.

    Script bytecode format (s16 LE values):
      - Speaker name block: -16 marker, followed by [speaker_id_glyph, name_glyphs..., -1]
      - Dialogue text line: sequence of glyph indices (0 to ~3500), terminated by -2
      - Control codes: various negative values (-1, -2, -5, -8, -16, -18, -24 etc.)

    The -16 marker signals a speaker change. The first glyph after -16 is
    a speaker ID (expression/pose code), followed by the actual character name
    glyphs, terminated by -1.

    Dialogue lines consist of glyph sequences terminated by -2 (display and wait).

    Returns a list of dialogue entries:
      [{"speaker": "シャナ", "text": "遅い！\\nいつまで寝てる気？", "voice_idx": 0},
       {"speaker": "＊選択肢", "text": "1. そんな訳ない。\\n2. いやらしいって？", "voice_idx": -1},
       ...]

    voice_idx: 该台词对应的章节内语音序号 (0-based)，-1 表示无语音。
    通过 -155 控制码（语音播放指令）识别，格式为 [-155, voice_idx, 0]。
    """
    MAX_GLYPH = 3500
    dialogues = []
    current_speaker = "???"
    current_voice_idx = -1  # 当前对话关联的语音索引，-1 表示无语音
    next_voice_idx = -1  # -155 读取到的语音索引，将分配给下一条台词
    pending_lines = []  # Accumulate multi-line text from the same speaker
    found_first_speaker = False  # Skip noise before the first -16 speaker marker

    # 选择肢前缀符号集合（0x81 页的标点符号，游戏用作选项标记）
    CHOICE_PREFIX_CHARS = set(
        "・：；゛゜´｀¨＾￣＿ヽヾゝゞ〃仝々〆〇ー―‐"
        "''""＋−±×÷＝≠＜＞≦≧∞∴♂♀°′″℃"
        "￥＄¢£％＃＆＊＠§☆★○●◎◇◆□■△▲▽▼※〒→←↑↓〓"
        "！，"
    )

    def _flush_pending():
        """将累积的对话行合并为一条记录"""
        nonlocal pending_lines, current_voice_idx
        if pending_lines:
            text = "\n".join(pending_lines)
            if text.strip():
                dialogues.append({"speaker": current_speaker, "text": text,
                                  "voice_idx": current_voice_idx})
            pending_lines = []
            current_voice_idx = -1  # 重置语音索引（flush 后清空，下次由 _apply_next_voice 赋值）

    def _apply_next_voice():
        """将 -155 读到的语音索引应用到当前台词（在 flush 旧台词之后调用）"""
        nonlocal current_voice_idx, next_voice_idx
        if next_voice_idx >= 0:
            current_voice_idx = next_voice_idx
            next_voice_idx = -1

    def _is_control_noise(text: str) -> bool:
        """检查文本是否是控制码噪声（纯符号字符，≤4字符）"""
        if len(text) > 4:
            return False
        noise_chars = set("　、。，．・：；？！゛゜´｀¨＾￣＿ヽヾゝゞ〃仝々〆〇ー―‐／＼〜‖｜…‥"
                          "''""（）〔〕［］｛｝〈〉《》「」『』【】＋−±×÷＝≠＜＞≦≧"
                          "∞∴♂♀°′″℃￥＄¢£％＃＆＊＠§☆★○●◎◇◆□■△▲▽▼※〒→←↑↓〓"
                          "０１２３４５６７８９"
                          "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
                          "αβγδεζηθικλμνξοπρστυφχψω"
                          "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
                          "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                          "─│┌┐┘└├┬┤┴┼━┃┏┓┛┗┣┳┫┻╋┠┯┨┷┿┝┰┥┸╂")
        return all(c in noise_chars for c in text)

    def _is_choice_line(text: str) -> tuple[bool, str]:
        """
        检查文本是否是选择肢（分支选项）行。
        选择肢格式: 前缀符号 + 实际选项文本 (≥2字符，且含日文内容)
        Returns: (is_choice, option_text_without_prefix)
        """
        if len(text) < 3:  # 前缀+至少2字符的选项文本
            return False, ""
        if text[0] in CHOICE_PREFIX_CHARS:
            option = text[1:]
            # 选项文本必须包含至少一个非符号字符（假名/汉字/字母）
            has_content = any(c not in CHOICE_PREFIX_CHARS and c != "　" for c in option)
            if has_content:
                return True, option
        return False, ""

    i = 0
    while i < len(data) - 2:
        v = struct.unpack("<h", data[i : i + 2])[0]

        # Voice play command: -155, voice_idx, 0
        # 注意：-155 总是出现在 -16 speaker marker 之前，
        # 它的语音属于下一条台词，而非当前台词
        if v == -155 and i + 6 <= len(data):
            vidx = struct.unpack("<h", data[i + 2 : i + 4])[0]
            if vidx >= 0:
                next_voice_idx = vidx
            i += 6  # 跳过 -155, voice_idx, 0
            continue

        # -5 控制码：后跟可变长度参数链，需要完整跳过
        # 参数链格式：-5, [subcmd, params..., 16]*, ...
        # 每个子命令（负值）以 glyph值16 作为终止标记
        # 子命令之间可能穿插小正整数参数
        if v == -5:
            i += 2  # 跳过 -5 本身
            while i < len(data) - 2:
                nv = struct.unpack("<h", data[i : i + 2])[0]
                if nv == -16 or nv == -155 or nv == -5 or nv == -2:
                    break  # 遇到已知指令标记，停止跳过
                if nv < 0:
                    # 子命令（负值）：跳过子命令及其参数，直到遇到终止标记 16
                    i += 2  # 跳过子命令本身
                    while i < len(data) - 2:
                        pv = struct.unpack("<h", data[i : i + 2])[0]
                        i += 2  # 跳过参数
                        if pv == 16:
                            break  # 16 是子命令终止标记
                        if pv == -16 or pv == -155 or pv == -5 or pv == -2:
                            i -= 2  # 回退，让外层循环处理
                            break
                    continue
                if nv >= 50:
                    break  # 遇到有效 glyph（文本开始），停止跳过
                i += 2  # 跳过小正整数参数
            continue

        # Speaker name marker: -16
        if v == -16:
            _flush_pending()
            _apply_next_voice()  # 将 -155 语音分配给即将开始的新台词
            found_first_speaker = True
            j = i + 2
            name_glyphs = []
            while j < len(data) - 2:
                nv = struct.unpack("<h", data[j : j + 2])[0]
                if nv == -1:
                    j += 2
                    break
                elif 0 <= nv < MAX_GLYPH:
                    name_glyphs.append(nv)
                    j += 2
                else:
                    j += 2
                    break
            if len(name_glyphs) >= 2:
                # First glyph is expression/pose code, skip; rest is character name
                name = "".join(glyph_to_char(g) for g in name_glyphs[1:]).strip()
                if name:
                    current_speaker = name
            i = j
            continue

        # Ruby 标记 -124 (开始): 跳过 -124 + prefix glyph, 后续文本由下方文本采集处理
        if v == -124:
            i += 4  # 跳过 -124 和紧跟的 prefix glyph (查表索引)
            continue

        # Ruby 标记 -123 (结束): 直接跳过
        if v == -123:
            i += 2
            continue

        # Dialogue text line: glyph sequence terminated by -2
        if 0 <= v < MAX_GLYPH and found_first_speaker:
            line_glyphs = []
            j = i
            while j < len(data) - 2:
                tv = struct.unpack("<h", data[j : j + 2])[0]
                if 0 <= tv < MAX_GLYPH:
                    line_glyphs.append(tv)
                    j += 2
                elif tv == -124:  # Ruby 标注开始：跳过标记 + prefix glyph
                    j += 4  # 跳过 -124 和 prefix
                elif tv == -123:  # Ruby 标注结束：跳过标记
                    j += 2
                elif tv == -2:  # 行结束/显示等待
                    j += 2
                    break
                elif tv == -1:  # 名字块终止（跳过这些残留）
                    j += 2
                    break
                else:
                    break

            if line_glyphs:
                text = "".join(glyph_to_char(g) for g in line_glyphs).strip()
                # 过滤：非空、不全是全角空格、不是控制码噪声
                # 有语音关联的台词(current_voice_idx >= 0)跳过噪声过滤，一定是合法台词
                # 如果一行超过 50% 是全角空格，视为初始化数据区噪声
                if text and not all(c == "　" for c in text) and (current_voice_idx >= 0 or not _is_control_noise(text)):
                    space_ratio = text.count("　") / len(text) if text else 1
                    if space_ratio < 0.5:
                        is_choice, choice_text = _is_choice_line(text)
                        if is_choice and choice_text.strip():
                            # 选择肢行：先flush之前的普通对话，再收集选择肢
                            _flush_pending()
                            # 往后继续扫描连续的选择肢行
                            choice_options = [choice_text.strip()]
                            # 当前这行已经处理完，从 j 继续找后续选择肢
                            peek = j
                            while peek < len(data) - 2:
                                pv = struct.unpack("<h", data[peek : peek + 2])[0]
                                if 0 <= pv < MAX_GLYPH:
                                    # 读取一整行
                                    pk_glyphs = []
                                    pk_j = peek
                                    while pk_j < len(data) - 2:
                                        ptv = struct.unpack("<h", data[pk_j : pk_j + 2])[0]
                                        if 0 <= ptv < MAX_GLYPH:
                                            pk_glyphs.append(ptv)
                                            pk_j += 2
                                        elif ptv == -124:  # Ruby 开始
                                            pk_j += 4
                                        elif ptv == -123:  # Ruby 结束
                                            pk_j += 2
                                        elif ptv == -2:
                                            pk_j += 2
                                            break
                                        elif ptv == -1:
                                            pk_j += 2
                                            break
                                        else:
                                            break
                                    if pk_glyphs:
                                        pk_text = "".join(glyph_to_char(g) for g in pk_glyphs).strip()
                                        pk_is_choice, pk_choice = _is_choice_line(pk_text)
                                        if pk_is_choice and pk_choice.strip():
                                            choice_options.append(pk_choice.strip())
                                            peek = pk_j
                                            continue
                                    # 不是选择肢行了，停止
                                    break
                                elif pv < 0 and pv not in (-16,):
                                    peek += 2  # 跳过控制码
                                    continue
                                else:
                                    break

                            # 输出选择肢块（至少2个选项才算真正的分支选择）
                            if len(choice_options) >= 2:
                                numbered = [f"{idx+1}. {opt}" for idx, opt in enumerate(choice_options)]
                                dialogues.append({
                                    "speaker": "＊選択肢",
                                    "text": "\n".join(numbered),
                                    "voice_idx": -1
                                })
                            else:
                                # 单选项：回退为普通对话行（保留原文含前缀）
                                pending_lines.append(text)
                            i = peek
                            continue
                        else:
                            pending_lines.append(text)

            i = j
            continue

        i += 2

    _flush_pending()

    return dialogues


# =============================================================================
# Main Extraction Pipeline
# =============================================================================

def find_iso_data_path(iso_dir: str) -> str:
    """Find the DATA directory within an extracted ISO."""
    # Try common patterns
    for candidate in [
        os.path.join(iso_dir, "DATA"),
        iso_dir,
    ]:
        if os.path.isdir(candidate):
            # Check for expected files
            for suffix in [";1", ""]:
                if os.path.exists(os.path.join(candidate, f"BK.AFS{suffix}")):
                    return candidate
    return iso_dir


def get_afs_path(data_dir: str, name: str) -> str:
    """Get actual path of an AFS file (handles PS2 ;1 suffix)."""
    for suffix in [";1", ""]:
        path = os.path.join(data_dir, f"{name}{suffix}")
        if os.path.exists(path):
            return path
    return None


def extract_images(
    data_dir: str,
    output_dir: str,
    afs_name: str,
    subfolder: str,
):
    """Extract and decode all images from an AFS container."""
    afs_path = get_afs_path(data_dir, f"{afs_name}.AFS")
    if not afs_path:
        print(f"  [SKIP] {afs_name}.AFS not found")
        return

    # Extract AFS to temp directory
    temp_dir = os.path.join(output_dir, ".tmp", afs_name)
    files = extract_afs(afs_path, temp_dir)

    # Decode each .obj to PNG
    png_dir = os.path.join(output_dir, subfolder)
    os.makedirs(png_dir, exist_ok=True)

    decoded = 0
    errors = 0
    for fpath in tqdm(files, desc=f"  Decoding {afs_name}"):
        fname = os.path.basename(fpath)
        if not fname.endswith(".obj") and not fname.endswith(".obj "):
            # Non-image file, just keep as-is
            continue

        try:
            with open(fpath, "rb") as f:
                data = f.read()

            img = decode_obj_image(data)
            out_name = fname.rstrip().replace(".obj", ".png")
            img.save(os.path.join(png_dir, out_name))
            decoded += 1
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"    [ERR] {fname}: {e}")

    print(f"  {afs_name}: {decoded} images decoded, {errors} errors")

    # Clean up temp
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def extract_voices(data_dir: str, output_dir: str, to_wav: bool = True):
    """Extract voice audio from VO.AFS."""
    afs_path = get_afs_path(data_dir, "VO.AFS")
    if not afs_path:
        print("  [SKIP] VO.AFS not found")
        return

    voice_dir = os.path.join(output_dir, "voice")
    files = extract_afs(afs_path, voice_dir)
    print(f"  VO: {len(files)} files extracted")

    if to_wav:
        # Check ffmpeg availability
        try:
            subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("  [WARN] ffmpeg not found, skipping ADX → WAV conversion")
            return

        converted = 0
        for fpath in tqdm(files, desc="  Converting ADX → WAV"):
            if not fpath.endswith(".adx"):
                continue
            wav_path = fpath.rsplit(".", 1)[0] + ".wav"
            if convert_adx_to_wav(fpath, wav_path):
                os.remove(fpath)  # Remove ADX after successful conversion
                converted += 1

        print(f"  VO: {converted} files converted to WAV")


def extract_scripts(data_dir: str, output_dir: str):
    """Extract script .obj files from SC.AFS."""
    afs_path = get_afs_path(data_dir, "SC.AFS")
    if not afs_path:
        print("  [SKIP] SC.AFS not found")
        return

    sc_dir = os.path.join(output_dir, "script")
    files = extract_afs(afs_path, sc_dir)
    print(f"  SC: {len(files)} script files extracted")


def extract_script_text(data_dir: str, output_dir: str):
    """Extract and decode dialogue text from SC.AFS script files."""
    afs_path = get_afs_path(data_dir, "SC.AFS")
    if not afs_path:
        print("  [SKIP] SC.AFS not found")
        return

    # 提取 AFS 到临时目录
    temp_dir = os.path.join(output_dir, ".tmp", "SC_text")
    files = extract_afs(afs_path, temp_dir)

    text_dir = os.path.join(output_dir, "text")
    os.makedirs(text_dir, exist_ok=True)

    total_dialogues = 0
    for fpath in sorted(files):
        fname = os.path.basename(fpath).rstrip()
        if not fname.endswith(".obj"):
            continue

        with open(fpath, "rb") as f:
            data = f.read()

        dialogues = decode_script_text(data)
        if not dialogues:
            continue

        total_dialogues += len(dialogues)

        # 输出为文本文件
        chapter_name = fname.replace(".obj", "")
        out_path = os.path.join(text_dir, f"{chapter_name}.txt")
        with open(out_path, "w", encoding="utf-8") as wf:
            for d in dialogues:
                wf.write(f"[{d['speaker']}]\n")
                for line in d["text"].split("\n"):
                    wf.write(f"  {line}\n")
                wf.write("\n")

        print(f"    {chapter_name}: {len(dialogues)} dialogues")

    print(f"  SC text: {total_dialogues} total dialogues decoded")

    # 清理临时目录
    import shutil

    shutil.rmtree(temp_dir, ignore_errors=True)


def extract_scn_and_voice(data_dir: str, output_dir: str, to_wav: bool = True):
    """
    提取台词剧本 (scn/) 和对应语音 (voice/)，参照 henneko 的输出格式。

    输出结构：
      output/
        scn/
          01.txt  — 第1章台词，每行: 音频文件名|角色名|台词
          02.txt  — 第2章
          ...
        voice/
          01_0001.wav  — 对应的语音文件
          01_0003.wav
          ...

    工作流程：
    1. 从 SC.AFS 提取脚本，解析台词及 -155 语音索引
    2. 从 VO.AFS 读取文件名表，建立章节内语音序号到 AFS 文件名的映射
    3. 输出 scn/*.txt (voice_name|speaker|text)
    4. 从 VO.AFS 提取关联的语音文件，解密 ADX 并转换为 WAV
    """
    # === 1. 提取并解析脚本 ===
    sc_afs = get_afs_path(data_dir, "SC.AFS")
    vo_afs = get_afs_path(data_dir, "VO.AFS")
    if not sc_afs:
        print("  [SKIP] SC.AFS not found")
        return
    if not vo_afs:
        print("  [SKIP] VO.AFS not found")
        return

    print("[SCN] Extracting scripts from SC.AFS ...")
    temp_dir = os.path.join(output_dir, ".tmp", "SC_scn")
    sc_files = extract_afs(sc_afs, temp_dir)

    # === 2. 构建 VO 文件名映射 ===
    print("[SCN] Building VO filename mapping ...")
    vo_num, vo_entries, vo_filenames = parse_afs(vo_afs)

    # 按章节前缀分组: {"01": [(afs_idx, "01_0001.adx"), ...], ...}
    ch_vo_files = {}
    for idx, name in sorted(vo_filenames.items()):
        parts = name.split("_", 1)
        if len(parts) == 2 and parts[0] in [f"{c:02d}" for c in range(1, 9)]:
            ch = parts[0]
            if ch not in ch_vo_files:
                ch_vo_files[ch] = []
            ch_vo_files[ch].append((idx, name))

    for ch in ch_vo_files:
        ch_vo_files[ch].sort(key=lambda x: x[0])  # 按 AFS 索引排序

    import re

    def _clean_scn_text(text: str) -> str:
        """清理 scn 台词文本，去除控制码残留和多余换行。"""
        # 去除换行符（多行合并为一行）
        text = text.replace("\n", "")
        # 去除控制码残留：任意字符 + ￣ 模式（兜底，-68 子命令参数残留）
        # 排除日文假名/汉字+￣（理论上不应出现，但以防万一）
        text = re.sub(r'[^\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3000]￣', '', text)
        # 去除独立的 ￣（行首或行尾）
        text = re.sub(r'^￣|￣$', '', text)
        # 去除 ＾＾＾・・ 等控制码噪声
        text = re.sub(r'[＾]{2,}[・]+', '', text)
        # 去除、。＾＾＾・・ 模式（含前导标点）
        text = re.sub(r'[、。][＾]+[・]+', '', text)
        # 去除尾部残余的纯符号噪声
        text = text.strip()
        return text

    # === 3. 解析每章脚本并输出 scn/*.txt ===
    scn_dir = os.path.join(output_dir, "scn")
    os.makedirs(scn_dir, exist_ok=True)

    # 收集需要提取的语音文件: {afs_idx: output_filename_without_ext}
    needed_voices = {}
    total_lines = 0
    total_voiced = 0

    for fpath in sorted(sc_files):
        fname = os.path.basename(fpath).rstrip()
        if not fname.endswith(".obj"):
            continue

        chapter = fname.replace(".obj", "")
        with open(fpath, "rb") as f:
            data = f.read()

        dialogues = decode_script_text(data)
        if not dialogues:
            continue

        # 章节的 VO 文件列表
        ch_voices = ch_vo_files.get(chapter, [])

        # 输出 scn/XX.txt
        out_path = os.path.join(scn_dir, f"{chapter}.txt")
        ch_line_count = 0
        ch_voiced_count = 0

        with open(out_path, "w", encoding="utf-8") as wf:
            for d in dialogues:
                vidx = d.get("voice_idx", -1)
                speaker = d["speaker"]
                # 清理文本：移除换行、去除控制码残留噪声
                text = _clean_scn_text(d["text"])

                if vidx >= 0 and vidx < len(ch_voices):
                    afs_idx, adx_name = ch_voices[vidx]
                    # 去掉 .adx 扩展名作为音频文件名
                    voice_name = adx_name.replace(".adx", "")
                    needed_voices[afs_idx] = voice_name
                    ch_voiced_count += 1
                else:
                    voice_name = "null"

                wf.write(f"{voice_name}|{speaker}|{text}\n")
                ch_line_count += 1

        total_lines += ch_line_count
        total_voiced += ch_voiced_count
        print(f"    {chapter}: {ch_line_count} lines, {ch_voiced_count} voiced")

    print(f"  SCN total: {total_lines} lines, {total_voiced} voiced")
    print(f"  Voice files to extract: {len(needed_voices)}")

    # === 4. 提取并转换语音文件 ===
    voice_dir = os.path.join(output_dir, "voice")
    os.makedirs(voice_dir, exist_ok=True)

    print(f"[VO] Extracting {len(needed_voices)} voice files from VO.AFS ...")

    # 按 offset 排序以顺序读取
    sorted_voices = sorted(needed_voices.items(), key=lambda x: vo_entries[x[0]][0])

    ok = fail = 0
    with open(vo_afs, "rb") as f:
        for afs_idx, voice_name in tqdm(sorted_voices, desc="  Extracting voices"):
            offset, size = vo_entries[afs_idx]
            f.seek(offset)
            adx_data = bytearray(f.read(size))

            if to_wav:
                # 解密（如果需要）并转换为 WAV
                if len(adx_data) >= 20 and adx_data[19] == 8:
                    decrypt_adx(adx_data)

                # 写临时 ADX 文件
                tmp_adx = os.path.join(voice_dir, f"{voice_name}.adx")
                wav_path = os.path.join(voice_dir, f"{voice_name}.wav")
                with open(tmp_adx, "wb") as wf:
                    wf.write(adx_data)

                result = subprocess.run(
                    ["ffmpeg", "-y", "-i", tmp_adx, "-acodec", "pcm_s16le", wav_path],
                    capture_output=True, timeout=60
                )
                os.remove(tmp_adx)  # 清理临时 ADX

                if result.returncode == 0:
                    ok += 1
                else:
                    fail += 1
            else:
                # 保留 ADX 格式（仍需解密）
                if len(adx_data) >= 20 and adx_data[19] == 8:
                    decrypt_adx(adx_data)
                adx_path = os.path.join(voice_dir, f"{voice_name}.adx")
                with open(adx_path, "wb") as wf:
                    wf.write(adx_data)
                ok += 1

    print(f"  Voice extraction: {ok} success, {fail} failed")

    # 清理临时目录
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"\n  Output: scn/ ({total_lines} lines), voice/ ({ok} files)")


def main():
    parser = argparse.ArgumentParser(
        description="Shakugan no Shana (PS2) — Asset Extractor"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to the extracted ISO DATA directory (containing *.AFS, *.BIN files)",
    )
    parser.add_argument(
        "--output",
        default="./output",
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["bk", "bu", "sp", "pt", "vo", "sc"],
        help="Resource types to extract: bk bu sp pt vo sc scn (default: all except scn)",
    )
    parser.add_argument(
        "--keep-adx",
        action="store_true",
        help="Keep raw ADX audio instead of converting to WAV",
    )
    args = parser.parse_args()

    data_dir = find_iso_data_path(args.data_dir)
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    types = [t.lower() for t in args.types]

    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Extracting: {', '.join(types)}")
    print()

    # Image types: AFS name, subfolder
    IMAGE_TYPES = {
        "bk": ("BK", "background"),
        "bu": ("BU", "bust"),
        "sp": ("SP", "sprite"),
        "pt": ("PT", "portrait"),
    }

    for t in types:
        if t in IMAGE_TYPES:
            afs_name, subfolder = IMAGE_TYPES[t]
            print(f"[{afs_name}] Extracting {subfolder} images...")
            extract_images(data_dir, output_dir, afs_name, subfolder)
            print()

    if "vo" in types:
        print("[VO] Extracting voice audio...")
        extract_voices(data_dir, output_dir, to_wav=not args.keep_adx)
        print()

    if "sc" in types:
        print("[SC] Extracting script data...")
        extract_scripts(data_dir, output_dir)
        # 同时解码文本
        print("[SC] Decoding dialogue text...")
        extract_script_text(data_dir, output_dir)
        print()

    if "scn" in types:
        print("[SCN+VO] Extracting dialogue scripts and voice audio...")
        extract_scn_and_voice(data_dir, output_dir, to_wav=not args.keep_adx)
        print()

    # Clean up temp directory
    tmp_dir = os.path.join(output_dir, ".tmp")
    if os.path.isdir(tmp_dir):
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("Done!")


if __name__ == "__main__":
    main()
