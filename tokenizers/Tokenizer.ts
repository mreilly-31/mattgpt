export type TokenizerState =
  | { type: "byte" }
  | { type: "tiktoken"; encoding: string };

export interface Tokenizer {
  vocabSize(): number;
  encode(text: string): number[];
  decode(ids: number[]): string;
  getState(): TokenizerState;
  debug(text: string): void;
}
