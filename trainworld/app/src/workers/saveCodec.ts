import { ZStream, Z_NO_FLUSH, Z_OK, Z_STREAM_END, zlibInflate, zlibInflateEnd, zlibInflateInit2 } from "pako";
import { compressGzip, decompressGzip, GZIP_DAMAGED, GZ_PART } from "./gzipCore";

export const SAVE_MAGIC = "TWG1";

export function saveHeaderLength(raw: Uint8Array): number | null {
  if (raw.length < 8 || new TextDecoder().decode(raw.subarray(0, 4)) !== SAVE_MAGIC) return null;
  return new DataView(raw.buffer, raw.byteOffset).getUint32(4, true);
}

// Metadata needs the track magic for the version check. Only a full read can verify the checksum.
function decompressSaveFront(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  const stream = new ZStream();
  stream.input = bytes;
  stream.avail_in = bytes.length;
  if (zlibInflateInit2(stream, 31) !== Z_OK) throw new Error(GZIP_DAMAGED);
  try {
    stream.output = new Uint8Array(8);
    let end = 8;
    while (stream.next_out < end) {
      if (stream.next_out === stream.output.length) {
        // Don't allocate a corrupt header's claimed length before seeing its bytes.
        const larger = new Uint8Array(Math.min(end, Math.max(GZ_PART, stream.output.length * 2)));
        larger.set(stream.output);
        stream.output = larger;
      }
      stream.avail_out = stream.output.length - stream.next_out;
      const status = zlibInflate(stream, Z_NO_FLUSH);
      if ((status !== Z_OK && status !== Z_STREAM_END) || stream.avail_out) throw new Error(GZIP_DAMAGED);
      if (end === 8) {
        const length = saveHeaderLength(stream.output);
        if (length === null) throw new Error(GZIP_DAMAGED);
        end += length + 4;
      }
    }
    return stream.output;
  } finally {
    zlibInflateEnd(stream);
  }
}

export const codecs = { compressGzip, decompressGzip, decompressSaveFront };
