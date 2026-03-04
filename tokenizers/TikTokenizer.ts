import { get_encoding, TiktokenEncoding, type Tiktoken } from "tiktoken";

const decoder = new TextDecoder();

type TikTokenizerState = {
  type: "tiktoken";
  encoding: string;
};

export class TikTokenizer {
  private encoding: string;
  private encoder: Tiktoken;
  private cachedVocabSize: number | null = null;

  constructor(encoding = "o200k_base") {
    this.encoding = encoding;
    this.encoder = get_encoding(encoding as TiktokenEncoding);
  }

  static fromState(state: TikTokenizerState): TikTokenizer {
    return new TikTokenizer(state.encoding);
  }

  getState(): TikTokenizerState {
    return { type: "tiktoken", encoding: this.encoding };
  }

  vocabSize(): number {
    if (this.cachedVocabSize === null) {
      this.cachedVocabSize = this.encoder.token_byte_values().length;
    }
    return this.cachedVocabSize;
  }

  encode(text: string): number[] {
    return Array.from(this.encoder.encode(text));
  }

  decode(ids: number[]): string {
    const bytes = this.encoder.decode(new Uint32Array(ids));
    return decoder.decode(bytes);
  }

  debug(text: string): void {
    console.log("[tokenizer] debug checks");
    const vocabSize = this.vocabSize();
    const encoded = this.encode(text);
    let minId = Infinity;
    let maxId = -Infinity;
    let outOfRange = 0;
    let nonInt = 0;
    const freqs = new Array(vocabSize).fill(0);
    for (let i = 0; i < encoded.length; i++) {
      const id = encoded[i];
      if (!Number.isInteger(id)) {
        nonInt += 1;
        continue;
      }
      if (id < 0 || id >= vocabSize) {
        outOfRange += 1;
        continue;
      }
      if (id < minId) minId = id;
      if (id > maxId) maxId = id;
      freqs[id] += 1;
    }
    const safeMin = minId === Infinity ? NaN : minId;
    const safeMax = maxId === -Infinity ? NaN : maxId;
    const totalValid = freqs.reduce((acc, cur) => acc + cur, 0);
    const top = freqs
      .map((count, id) => ({ id, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 5);
    console.log(
      `[tokenizer] id_range=${safeMin}-${safeMax} out_of_range=${outOfRange} non_int=${nonInt}`
    );
    if (totalValid > 0) {
      const topStr = top
        .map((entry) => `${entry.id}:${((entry.count / totalValid) * 100).toFixed(2)}%`)
        .join(" ");
      console.log(`[tokenizer] top_ids=${topStr}`);
    }

    const sampleOffsets = [
      0,
      Math.max(0, Math.floor(text.length / 2) - 100),
      Math.max(0, text.length - 200)
    ];
    sampleOffsets.forEach((start, idx) => {
      const slice = text.slice(start, start + 200);
      const enc = this.encode(slice);
      const dec = this.decode(enc);
      const exact = dec === slice;
      let mismatch = -1;
      if (!exact) {
        const len = Math.min(slice.length, dec.length);
        for (let i = 0; i < len; i++) {
          if (slice[i] !== dec[i]) {
            mismatch = i;
            break;
          }
        }
        if (mismatch === -1 && slice.length !== dec.length) {
          mismatch = len;
        }
      }
      const label = exact ? "exact" : `mismatch_at=${mismatch}`;
      console.log(
        `[tokenizer] sample${idx + 1} chars=${slice.length} tokens=${enc.length} ${label}`
      );
    });
  }

  free(): void {
    this.encoder.free();
  }
}
