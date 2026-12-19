"""Local, pinned GGUF v3 conversion for the study's pre-MTP llama.cpp build."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

REPO = "https://huggingface.co/chaoliangUNSW/Jev-Style-Qwen3.5-2B-Decision-GGUF"
REV = "2b5022c05041fd87a8f3a826d23208627b7381da"
SOURCE = "Jev-Style-Qwen3.5-2B-Decision-Q4_K_M.gguf"
FILE = SOURCE.replace(".gguf", "-no-mtp.gguf")
OUTPUT_DIGEST = "a8d5bf073411a539a754caf065691ec4c1fbe6114b4ddb03f8edd2da16f1f1fc"
DIGEST = "f3c14cd9d6d314d22f22ec527914e1cb7b5a9043823d4e815c0d232a9cd16cf6"


def convert(folder):
    """In exact upstream GGUF. Write a separate first-token model without the trailing NextN block.

    Offsets apply only to this SHA-256. All 320 ordinary tensor payloads keep their original
    alignment and bytes. No requantization or inference runtime change.
    """
    with (folder / SOURCE).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("unexpected decision model revision")
        source.seek(0)
        header = bytearray(source.read(10_954_592))
        # The last 15 tensor descriptors are blk.24, an optional multi-token predictor.
        end = header.index(b"blk.24.attn_k.weight") - 8
        size = int.from_bytes(header[end - 8:end], "little") + 2048 * 4  # last F32 norm
        header[8:16] = (320).to_bytes(8, "little")
        header[16:24] = (34).to_bytes(8, "little")
        header[220] = 24  # qwen35.block_count
        header[964] = 24  # recurrent_layers array length
        del header[end:]
        del header[996]  # last recurrent_layers flag
        del header[681:724]  # nextn_predict_layers key and value
        header.extend(bytes(-len(header) % 32))
        with NamedTemporaryFile(dir=folder) as out:
            out.write(header)
            while size:
                chunk = source.read(min(size, 1024 * 1024))
                if not chunk:
                    raise ValueError("truncated tensor section")
                out.write(chunk)
                size -= len(chunk)
            out.seek(0)
            if hashlib.file_digest(out, "sha256").hexdigest() != OUTPUT_DIGEST:
                raise ValueError("converted model checksum mismatch")
            (folder / FILE).hardlink_to(out.name)


if __name__ == "__main__":
    convert(Path(__file__).resolve().parents[1] / "models/gguf")
