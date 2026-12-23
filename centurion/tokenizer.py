"""Byte-level tokenizer for the tiny models.

The full spec uses a 200k byte-level BPE. Tiny models use the 256 raw
bytes it is built on, so nothing has to be downloaded and every string
round-trips exactly.
"""


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")

    def decode_one(self, i: int) -> str:
        b = bytes([int(i) % 256])
        s = b.decode("utf-8", errors="replace")
        return {"\n": "⏎", " ": "␣", "\t": "⇥"}.get(s, s if s.isprintable() else f"<{int(i):02x}>")
