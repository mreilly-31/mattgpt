type ByteTokenizerState = {
  type: "byte";
};

const encoder = new TextEncoder();
const decoder = new TextDecoder();

// pretty much an empty tokenizer
// will iterate further, bpe is a whole other problem
// and im not trying to learn bpe right now
export class ByteTokenizer {
  static fromState(_state: ByteTokenizerState): ByteTokenizer {
    return new ByteTokenizer();
  }

  getState(): ByteTokenizerState {
    return { type: "byte" };
  }

  train(_text: string, _vocabSize: number): void {
    // Byte tokenizer requires no training.
  }

  vocabSize(): number {
    return 256;
  }

  encode(text: string): number[] {
    return Array.from(encoder.encode(text));
  }

  decode(ids: number[]): string {
    return decoder.decode(new Uint8Array(ids));
  }

  debug(text: string, vocabSize = 256): void {
    console.log("[tokenizer] debug checks");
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
}
