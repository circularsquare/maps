import { codecs } from "./saveCodec";

onmessage = ({ data }: MessageEvent<{ seq: number; op: keyof typeof codecs; bytes: Uint8Array; maxBytes: number }>) => {
  try {
    const bytes = codecs[data.op](data.bytes, data.maxBytes);
    postMessage({ seq: data.seq, bytes }, { transfer: [bytes.buffer] });
  } catch (error) {
    postMessage({ seq: data.seq, error: String(error) });
  }
};
