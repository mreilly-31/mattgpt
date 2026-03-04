import readline from "node:readline";
import { TikTokenizer } from "../tokenizers/TikTokenizer";
import { MattGPT } from "../structures/MattGPT";
import { sampleText, type SamplingOptions } from "./greedySample";

type InferOptions = {
  promptArg: string | null;
  prompt: string;
  maxNewTokens: number;
  contextLength: number;
  vocabSize: number;
  sampling: SamplingOptions;
};

export const runInference = (
  model: MattGPT,
  tokenizer: TikTokenizer,
  options: InferOptions
): void => {
  console.log("[infer] mode enabled");
  console.log(
    `[infer] decoding temperature=${options.sampling.temperature} top_k=${options.sampling.topK} top_p=${options.sampling.topP} repetition_penalty=${options.sampling.repetitionPenalty} no_repeat_ngram=${options.sampling.noRepeatNgramSize}`
  );
  if (options.promptArg) {
    const output = sampleText(
      model,
      tokenizer,
      options.promptArg,
      options.maxNewTokens,
      options.contextLength,
      options.vocabSize,
      false,
      options.sampling
    );
    console.log(output);
    process.exit(0);
  }

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    terminal: true
  });
  rl.setPrompt("prompt> ");
  rl.prompt();
  rl.on("line", (line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      rl.prompt();
      return;
    }
    if (trimmed === "exit" || trimmed === "quit") {
      rl.close();
      return;
    }
    const output = sampleText(
      model,
      tokenizer,
      trimmed,
      options.maxNewTokens,
      options.contextLength,
      options.vocabSize,
      false,
      options.sampling
    );
    console.log(output);
    rl.prompt();
  });
  rl.on("close", () => {
    process.exit(0);
  });
  process.on("SIGINT", () => rl.close());
  process.on("SIGTERM", () => rl.close());
  // Keep process alive for interactive inference.
  process.stdin.resume();
};
