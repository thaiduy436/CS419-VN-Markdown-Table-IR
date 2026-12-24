"""Index Compression: Delta-Gap Encoding and Variable Byte (VByte) Binary Codec.

Implements the exact lossless inverted-index compression algorithms from
Manning, Raghavan & Schütze — Introduction to Information Retrieval (Ch. 5.3),
extended to compress 2D table-coordinate posting lists:
    (doc_id_gap, tf, z0, z1, z2, z3, num_occ, [(zone, table_id+1, row+1, col+1, pos_gap), ...])
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from vn_table_ir.schemas import Posting


def delta_encode(sorted_ints: Sequence[int]) -> List[int]:
    """Convert a non-decreasing integer sequence into delta gaps."""
    if not sorted_ints:
        return []
    gaps = [sorted_ints[0]]
    prev = sorted_ints[0]
    for val in sorted_ints[1:]:
        gap = val - prev
        if gap < 0:
            raise ValueError(f"Sequence must be non-decreasing: {prev} -> {val}")
        gaps.append(gap)
        prev = val
    return gaps


def delta_decode(gaps: Sequence[int]) -> List[int]:
    """Reconstruct original non-decreasing integers from delta gaps."""
    if not gaps:
        return []
    out = [gaps[0]]
    acc = gaps[0]
    for g in gaps[1:]:
        acc += g
        out.append(acc)
    return out


def vbyte_encode_int(n: int) -> bytes:
    """Encode a single non-negative integer using Variable Byte (VByte) encoding.

    Convention (Manning IIR Ch. 5.3.1):
      - 7 payload bits per byte (big-endian order of 7-bit groups).
      - MSB = 0 for continuation bytes; MSB = 1 (0x80) for the terminating byte.
    """
    if n < 0:
        raise ValueError(f"VByte requires non-negative integer, got {n}")
    buf = [n & 0x7F]
    n >>= 7
    while n > 0:
        buf.append(n & 0x7F)
        n >>= 7
    buf.reverse()
    buf[-1] |= 0x80  # Set termination bit on last byte
    return bytes(buf)


def vbyte_encode_list(numbers: Sequence[int]) -> bytes:
    """Encode a sequence of non-negative integers into a single VByte bitstream."""
    out = bytearray()
    for n in numbers:
        if n < 0:
            raise ValueError(f"VByte requires non-negative integer, got {n}")
        if n < 128:
            out.append(n | 0x80)
        elif n < 16384:
            out.append((n >> 7) & 0x7F)
            out.append((n & 0x7F) | 0x80)
        else:
            chunks = [n & 0x7F]
            val = n >> 7
            while val > 0:
                chunks.append(val & 0x7F)
                val >>= 7
            for i in range(len(chunks) - 1, 0, -1):
                out.append(chunks[i])
            out.append(chunks[0] | 0x80)
    return bytes(out)


def vbyte_decode_list(data: bytes) -> List[int]:
    """Decode a VByte bitstream back into its exact sequence of non-negative integers."""
    out: List[int] = []
    n = 0
    for b in data:
        if b & 0x80:
            out.append((n << 7) | (b & 0x7F))
            n = 0
        else:
            n = (n << 7) | b
    return out


def encode_posting_list(postings: Sequence[Posting]) -> bytes:
    """Compress a doc-ID-sorted posting list with Delta-gap + Variable Byte encoding.

    For each posting:
      - doc_id is delta-encoded across the posting list.
      - occurrences within a document are grouped; pos is delta-encoded within
        the same (zone, table_id, row, col) coordinate, and table_id/row/col
        are shifted by +1 so -1 maps cleanly to 0.
    """
    stream: List[int] = [len(postings)]
    prev_doc_id = 0
    for idx, p in enumerate(postings):
        doc_gap = p.doc_int_id if idx == 0 else (p.doc_int_id - prev_doc_id)
        if doc_gap < 0:
            raise ValueError("Posting list must be sorted by ascending doc_int_id")
        prev_doc_id = p.doc_int_id

        z0, z1, z2, z3 = p.zone_tfs
        stream.extend((doc_gap, p.tf, z0, z1, z2, z3, len(p.occurrences)))

        prev_coord: Tuple[int, int, int, int] = (-1, -2, -2, -2)
        prev_pos = 0
        for zone, table_id, row, col, pos in p.occurrences:
            coord = (zone, table_id, row, col)
            if coord == prev_coord and pos >= prev_pos:
                pos_val = pos - prev_pos
            else:
                pos_val = pos
            prev_coord = coord
            prev_pos = pos
            stream.extend((zone, table_id + 1, row + 1, col + 1, pos_val))

    return vbyte_encode_list(stream)


def decode_posting_list(blob: bytes) -> List[Posting]:
    """Decompress a Delta+VByte binary posting list back to exact Posting objects."""
    nums = vbyte_decode_list(blob)
    if not nums:
        return []
    count = nums[0]
    i = 1
    postings: List[Posting] = []
    doc_id = 0
    for idx in range(count):
        doc_gap = nums[i]
        tf = nums[i + 1]
        z0, z1, z2, z3 = nums[i + 2], nums[i + 3], nums[i + 4], nums[i + 5]
        num_occ = nums[i + 6]
        i += 7

        doc_id = doc_gap if idx == 0 else (doc_id + doc_gap)

        occs: List[Tuple[int, int, int, int, int]] = []
        prev_coord: Tuple[int, int, int, int] = (-1, -2, -2, -2)
        prev_pos = 0
        for _ in range(num_occ):
            zone = nums[i]
            table_id = nums[i + 1] - 1
            row = nums[i + 2] - 1
            col = nums[i + 3] - 1
            pos_val = nums[i + 4]
            i += 5

            coord = (zone, table_id, row, col)
            if coord == prev_coord:
                pos = prev_pos + pos_val
            else:
                pos = pos_val
            prev_coord = coord
            prev_pos = pos
            occs.append((zone, table_id, row, col, pos))

        postings.append(
            Posting(
                doc_int_id=doc_id,
                tf=tf,
                zone_tfs=(z0, z1, z2, z3),
                occurrences=occs,
            )
        )
    return postings


def raw_fixed_int32_size(postings: Sequence[Posting]) -> int:
    """Uncompressed fixed 32-bit integer layout size in bytes for Coordinate/Positional posting list."""
    total_ints = 1  # count
    for p in postings:
        total_ints += 7  # doc_id, tf, z0..z3, num_occ
        total_ints += 5 * len(p.occurrences)
    return total_ints * 4  # 4 bytes per int32


def encode_standard_posting_list(postings: Sequence[Posting]) -> bytes:
    """Compress a Standard Inverted Index posting list [(doc_id, tf), ...] with Delta-gap + VByte.

    Used for direct quantitative comparison between Standard Inverted Index and
    Fielded Coordinate/Positional Inverted Index (CS419 Mục 4).
    """
    stream: List[int] = [len(postings)]
    prev_doc_id = 0
    for idx, p in enumerate(postings):
        doc_gap = p.doc_int_id if idx == 0 else (p.doc_int_id - prev_doc_id)
        if doc_gap < 0:
            raise ValueError("Posting list must be sorted by ascending doc_int_id")
        prev_doc_id = p.doc_int_id
        stream.extend((doc_gap, p.tf))
    return vbyte_encode_list(stream)


def decode_standard_posting_list(blob: bytes) -> List[Tuple[int, int]]:
    """Decompress a Delta+VByte Standard Inverted Index posting list back to [(doc_id, tf), ...]."""
    nums = vbyte_decode_list(blob)
    if not nums:
        return []
    count = nums[0]
    out: List[Tuple[int, int]] = []
    doc_id = 0
    i = 1
    for idx in range(count):
        doc_gap = nums[i]
        tf = nums[i + 1]
        i += 2
        doc_id = doc_gap if idx == 0 else (doc_id + doc_gap)
        out.append((doc_id, tf))
    return out


def raw_standard_int32_size(postings: Sequence[Posting]) -> int:
    """Uncompressed fixed 32-bit integer layout size for Standard Inverted Index [(doc_id, tf)]."""
    return (1 + 2 * len(postings)) * 4


def encode_docid_gaps_only(doc_ids: Sequence[int]) -> bytes:
    """Utility for pure docID-list delta+VByte compression benchmarks."""
    return vbyte_encode_list(delta_encode(doc_ids))


def decode_docid_gaps_only(blob: bytes) -> List[int]:
    """Utility for decoding pure docID-list delta+VByte bitstreams."""
    return delta_decode(vbyte_decode_list(blob))
