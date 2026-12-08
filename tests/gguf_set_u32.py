#!/usr/bin/env python3
"""Copy a GGUF file with one 32-bit unsigned metadata value changed.

    tests/gguf_set_u32.py IN.gguf OUT.gguf KEY VALUE

Used to give llama.cpp's synthetic test models a realistic setting, such as a
small minimax-m3.attention.indexer.top_k, so that block selection is exercised.
"""
import struct
import sys

src, dst, key, value = sys.argv[1], sys.argv[2], sys.argv[3].encode(), int(sys.argv[4])
data = bytearray(open(src, "rb").read())
# a key is stored as its length, its bytes, then the value's type and the value
at = data.index(struct.pack("<Q", len(key)) + key) + 8 + len(key)
kind, old = struct.unpack_from("<II", data, at)
if kind != 4:
    sys.exit(f"{key.decode()}: not a 32-bit unsigned value (type {kind})")
struct.pack_into("<I", data, at + 4, value)
open(dst, "wb").write(data)
print(f"{key.decode()}: {old} -> {value}")
