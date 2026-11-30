import { Tensor } from "../structures";
import type { Tokenizer } from "../tokenizers/Tokenizer";
import { MattGPT, type MattGPTCache } from "../structures/MattGPT";

export type SamplingOptions = {
  temperature: number;
  topK: number;
  topP: number;
  repetitionPenalty: number;
  noRepeatNgramSize: number;
};

const defaultSamplingOptions: SamplingOptions = {
  temperature: 0.8,
  topK: 40,
  topP: 0.95,
  repetitionPenalty: 1.1,
  noRepeatNgramSize: 3
};

const argmax = (values: Float32Array | number[]): number => {
  let bestId = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const val = values[i];
    if (val > bestVal) {
      bestVal = val;
      bestId = i;
    }
  }
  return bestId;
};

const applyRepetitionPenalty = (
  scores: number[],
  seenIds: number[],
  penalty: number
): void => {
  if (!Number.isFinite(penalty) || penalty <= 1) return;
  const seen = new Set(seenIds);
  for (const tokenId of seen) {
    const current = scores[tokenId];
    if (!Number.isFinite(current)) continue;
    scores[tokenId] = current >= 0 ? current / penalty : current * penalty;
  }
};

const applyNoRepeatNgram = (
  scores: number[],
  ids: number[],
  ngramSize: number
): void => {
  if (!Number.isInteger(ngramSize) || ngramSize < 2) return;
  const prefixLength = ngramSize - 1;
  if (ids.length < prefixLength) return;

  const prefixStart = ids.length - prefixLength;
  const banned = new Set<number>();
  for (let i = 0; i + ngramSize <= ids.length; i++) {
    let matchesPrefix = true;
    for (let j = 0; j < prefixLength; j++) {
      if (ids[i + j] !== ids[prefixStart + j]) {
        matchesPrefix = false;
        break;
      }
    }
    if (matchesPrefix) {
      banned.add(ids[i + prefixLength]);
    }
  }
  for (const tokenId of banned) {
    scores[tokenId] = Number.NEGATIVE_INFINITY;
  }
};

const sampleFromScores = (
  rawScores: Float32Array,
  options: SamplingOptions,
  generatedIds: number[]
): number => {
  const scores = Array.from(rawScores);

  applyRepetitionPenalty(scores, generatedIds, options.repetitionPenalty);
  applyNoRepeatNgram(scores, generatedIds, options.noRepeatNgramSize);

  let candidateIds: number[] = [];
  for (let i = 0; i < scores.length; i++) {
    if (Number.isFinite(scores[i])) {
      candidateIds.push(i);
    }
  }
  if (candidateIds.length === 0) {
    return argmax(rawScores);
  }

  const topK = Math.max(0, Math.floor(options.topK));
  if (topK > 0 && candidateIds.length > topK) {
    candidateIds.sort((a, b) => scores[b] - scores[a]);
    candidateIds = candidateIds.slice(0, topK);
  }

  const temperature = options.temperature;
  if (!Number.isFinite(temperature) || temperature <= 0) {
    let bestId = candidateIds[0];
    let bestVal = scores[bestId];
    for (let i = 1; i < candidateIds.length; i++) {
      const tokenId = candidateIds[i];
      const score = scores[tokenId];
      if (score > bestVal) {
        bestVal = score;
        bestId = tokenId;
      }
    }
    return bestId;
  }

  const scaled = new Array(candidateIds.length);
  let maxScaled = -Infinity;
  for (let i = 0; i < candidateIds.length; i++) {
    const scaledVal = scores[candidateIds[i]] / temperature;
    scaled[i] = scaledVal;
    if (scaledVal > maxScaled) {
      maxScaled = scaledVal;
    }
  }

  const probs = new Array(candidateIds.length);
  let probSum = 0;
  for (let i = 0; i < scaled.length; i++) {
    const prob = Math.exp(scaled[i] - maxScaled);
    probs[i] = prob;
    probSum += prob;
  }
  if (!(probSum > 0) || !Number.isFinite(probSum)) {
    return candidateIds[0];
  }

  const topP = options.topP;
  if (Number.isFinite(topP) && topP > 0 && topP < 1) {
    const ranked = candidateIds
      .map((tokenId, idx) => ({ tokenId, prob: probs[idx] }))
      .sort((a, b) => b.prob - a.prob);
    const keep: { tokenId: number; prob: number }[] = [];
    let cumulative = 0;
    for (let i = 0; i < ranked.length; i++) {
      keep.push(ranked[i]);
      cumulative += ranked[i].prob / probSum;
      if (cumulative >= topP) {
        break;
      }
    }
    let keptSum = 0;
    for (let i = 0; i < keep.length; i++) {
      keptSum += keep[i].prob;
    }
    const draw = Math.random() * keptSum;
    let cursor = 0;
    for (let i = 0; i < keep.length; i++) {
      cursor += keep[i].prob;
      if (draw <= cursor) {
        return keep[i].tokenId;
      }
    }
    return keep[keep.length - 1].tokenId;
  }

  const draw = Math.random() * probSum;
  let cursor = 0;
  for (let i = 0; i < candidateIds.length; i++) {
    cursor += probs[i];
    if (draw <= cursor) {
      return candidateIds[i];
    }
  }
  return candidateIds[candidateIds.length - 1];
};

export const sampleText = (
  model: MattGPT,
  tokenizer: Tokenizer,
  promptText: string,
  tokensToGenerate: number,
  contextLength: number,
  vocabSize: number,
  restoreTrain: boolean,
  sampling?: Partial<SamplingOptions>
): string => {
  const options: SamplingOptions = {
    ...defaultSamplingOptions,
    ...(sampling ?? {})
  };
  model.eval();
  const tape = model.parameters()[0]?.tape;
  const runWithoutGrad = <T>(fn: () => T): T =>
    tape ? tape.noGrad(fn) : fn();

  try {
    let promptIds = tokenizer.encode(promptText);
    if (promptIds.length === 0 || tokensToGenerate <= 0) {
      return tokenizer.decode(promptIds);
    }

    return runWithoutGrad(() => {
      const warmupContext = promptIds.slice(-contextLength);
      const warmupInput = Tensor.fromArray(
        [1, warmupContext.length],
        warmupContext
      );
      let {
        logits,
        cache
      }: { logits: Tensor; cache: MattGPTCache } = model.forwardWithCache(
        warmupInput
      );

      for (let step = 0; step < tokensToGenerate; step++) {
        const seqLen = logits.shape[1];
        const lastLogits = logits.view([seqLen, vocabSize]).data;
        const lastIndex = seqLen - 1;
        const offset = lastIndex * vocabSize;
        const nextId = sampleFromScores(
          lastLogits.subarray(offset, offset + vocabSize),
          options,
          promptIds
        );
        promptIds.push(nextId);
        if (step === tokensToGenerate - 1) {
          break;
        }
        if (cache.tokenCount >= contextLength) {
          // Absolute positional embeddings are baked into cached K/V, so
          // sliding past contextLength requires re-prefilling the active window.
          const windowContext = promptIds.slice(-contextLength);
          const windowInput = Tensor.fromArray(
            [1, windowContext.length],
            windowContext
          );
          const nextResult = model.forwardWithCache(windowInput);
          logits = nextResult.logits;
          cache = nextResult.cache;
        } else {
          const nextInput = Tensor.fromArray([1, 1], [nextId]);
          const nextResult = model.forwardWithCache(nextInput, cache);
          logits = nextResult.logits;
          cache = nextResult.cache;
        }
      }
      return tokenizer.decode(promptIds);
    });
  } finally {
    if (restoreTrain) {
      model.train();
    }
  }
};

export const greedySample = (
  model: MattGPT,
  tokenizer: Tokenizer,
  promptText: string,
  tokensToGenerate: number,
  contextLength: number,
  vocabSize: number,
  restoreTrain: boolean
): string => {
  return sampleText(
    model,
    tokenizer,
    promptText,
    tokensToGenerate,
    contextLength,
    vocabSize,
    restoreTrain,
    { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, noRepeatNgramSize: 0 }
  );
};
