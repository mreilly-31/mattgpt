/**
 * I've gone a little overboard on splitting out functionality into helpers
 * I want this file to be as simple as possible to illustrate
 * both model config and training loop
 *
 * everything is heavily class based
 * this will allow me to hopefully easily extend functionality without
 * changing interfaces too much
 */

import fs from "node:fs";
import path from "node:path";
import { config } from "./config";
import type { TrainerCheckpointState } from "./data/checkpoints";
import { encodeTextFileToTokenFile } from "./data/encodeTextFileToTokenFile";
import { loadModelCheckpoint } from "./data/checkpoints";
import { runInference } from "./data/infer";
import { readTextFile } from "./data/readTextFile";
import { runTraining } from "./data/train";
import { ByteTokenizer } from "./tokenizers/ByteTokenizer";
import { TikTokenizer } from "./tokenizers/TikTokenizer";
import type { Tokenizer, TokenizerState } from "./tokenizers/Tokenizer";
import { AdamW, MattGPT, Tape } from "./structures";
import { WasmMatmul } from "./structures/WasmMatmul";

const dataPath = config.data.path;
const datasetStem = path.basename(dataPath, path.extname(dataPath));
const inferMode = process.argv.includes("--infer");
const overfit = process.argv.includes("--overfit");
const debugStats = process.argv.includes("--debug-stats") || overfit;
const debugTokenizer = process.argv.includes("--debug-tokenizer");
const maxStepsEnv = Number(process.env.MAX_STEPS ?? 0);
const maxSteps =
  maxStepsEnv > 0 ? maxStepsEnv : overfit ? 500 : config.train.baseSteps;
const dataMaxBytes = config.data.maxBytes;
const logEveryEnv = Number(process.env.LOG_EVERY ?? 0);
const logEvery =
  logEveryEnv > 0 ? logEveryEnv : overfit ? 10 : config.train.logEvery;
const sampleEvery = overfit ? 0 : config.train.sampleEvery;
const readNumberArg = (flag: string, fallback: number): number => {
  const idx = process.argv.indexOf(flag);
  if (idx === -1) return fallback;
  const raw = process.argv[idx + 1];
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    console.warn(`[setup] invalid ${flag} value "${raw}", using ${fallback}`);
    return fallback;
  }
  return parsed;
};
const promptArg = (() => {
  const idx = process.argv.indexOf("--prompt");
  if (idx !== -1 && process.argv[idx + 1]) {
    return process.argv[idx + 1];
  }
  return null;
})();
const inferTemperature = readNumberArg("--temperature", 0.8);
const inferTopK = Math.max(0, Math.floor(readNumberArg("--top-k", 40)));
const inferTopP = Math.min(1, Math.max(0, readNumberArg("--top-p", 0.95)));
const inferRepetitionPenalty = readNumberArg("--repetition-penalty", 1.1);
const inferNoRepeatNgram = Math.max(
  0,
  Math.floor(readNumberArg("--no-repeat-ngram", 3))
);
const useBestCheckpoint = process.argv.includes("--best");

const useWasmMatmul = process.env.WASM_MATMUL !== "0";
const useWasmLayerNorm = process.env.WASM_LAYERNORM !== "0";
const useWasmCrossEntropy = process.env.WASM_CROSSENTROPY !== "0";
const useWasmLinear = process.env.WASM_LINEAR !== "0";
const useWasmAttention = process.env.WASM_ATTENTION !== "0";
const useWasmAdamW = process.env.WASM_ADAMW !== "0";
if (
  useWasmMatmul ||
  useWasmLayerNorm ||
  useWasmCrossEntropy ||
  useWasmLinear ||
  useWasmAttention ||
  useWasmAdamW
) {
  WasmMatmul.loadSync();
  const enabled = [
    useWasmMatmul ? "matmul" : null,
    useWasmLayerNorm ? "layernorm" : null,
    useWasmCrossEntropy ? "crossEntropy" : null,
    useWasmLinear ? "linear" : null,
    useWasmAttention ? "attention" : null,
    useWasmAdamW ? "adamw" : null
  ].filter(Boolean);
  console.log(`[setup] wasm enabled: ${enabled.join(", ")}`);
}

const tokenizerPath = `checkpoints/${datasetStem}.tokenizer.json`;
const tokenizerType = config.tokenizer.type ?? "tiktoken";
const tokenizerKey =
  tokenizerType === "byte" ? "byte" : `tiktoken:${config.tokenizer.encoding}`;
const buildTokenizer = (): Tokenizer =>
  tokenizerType === "byte"
    ? new ByteTokenizer()
    : new TikTokenizer(config.tokenizer.encoding);
const loadTokenizerState = (saved: TokenizerState): Tokenizer | null => {
  if (saved?.type === "byte" && tokenizerType === "byte") {
    return ByteTokenizer.fromState(saved);
  }
  if (
    saved?.type === "tiktoken" &&
    tokenizerType === "tiktoken" &&
    saved.encoding === config.tokenizer.encoding
  ) {
    return TikTokenizer.fromState(saved);
  }
  return null;
};

let tokenizer: Tokenizer;
if (fs.existsSync(tokenizerPath)) {
  const saved = JSON.parse(
    fs.readFileSync(tokenizerPath, "utf8")
  ) as TokenizerState;
  const restored = loadTokenizerState(saved);
  if (restored) {
    console.log(`[tokenizer] loading saved tokenizer (${tokenizerKey})`);
    tokenizer = restored;
  } else {
    console.log(`[tokenizer] tokenizer config changed, using ${tokenizerKey}`);
    tokenizer = buildTokenizer();
    if (!inferMode) {
      fs.mkdirSync("checkpoints", { recursive: true });
      fs.writeFileSync(tokenizerPath, JSON.stringify(tokenizer.getState()));
    }
  }
} else {
  console.log(`[tokenizer] using ${tokenizerKey}`);
  tokenizer = buildTokenizer();
  if (!inferMode) {
    fs.mkdirSync("checkpoints", { recursive: true });
    fs.writeFileSync(tokenizerPath, JSON.stringify(tokenizer.getState()));
  }
}

const vocabSize = tokenizer.vocabSize();
if (!Number.isFinite(vocabSize) || vocabSize <= 0) {
  throw new Error(`Tokenizer vocabSize is invalid: ${vocabSize}`);
}

const encodedPath = `checkpoints/${datasetStem}.tokens.bin`;
const encodedMetaPath = `checkpoints/${datasetStem}.tokens.meta.json`;
let tokenCount = 0;

if (!inferMode) {
  const dataFileStat = fs.statSync(dataPath);
  const dataFileSize = dataFileStat.size;
  const dataFileMtimeMs = Math.trunc(dataFileStat.mtimeMs);
  const dataLimitBytes =
    dataMaxBytes && dataMaxBytes > 0
      ? Math.min(dataMaxBytes, dataFileSize)
      : dataFileSize;
  const dataPreviewBytes = Math.min(1_000_000, dataLimitBytes);
  if (dataLimitBytes !== dataFileSize) {
    console.log(`[setup] data capped at ${dataLimitBytes} bytes`);
  }

  if (debugTokenizer) {
    console.log("[setup] loading dataset preview");
    const datasetText = readTextFile(dataPath, dataPreviewBytes);
    tokenizer.debug(datasetText);
  }

  const shouldRebuildTokens = (): boolean => {
    if (!fs.existsSync(encodedPath) || !fs.existsSync(encodedMetaPath)) {
      return true;
    }
    try {
      const meta = JSON.parse(fs.readFileSync(encodedMetaPath, "utf8"));
      return (
        meta?.tokenizerKey !== tokenizerKey ||
        meta?.vocabSize !== vocabSize ||
        meta?.dataLimitBytes !== dataLimitBytes ||
        meta?.sourceFileSize !== dataFileSize ||
        meta?.sourceFileMtimeMs !== dataFileMtimeMs
      );
    } catch {
      return true;
    }
  };
  if (shouldRebuildTokens()) {
    console.log(`[tokenizer] encoding dataset with ${tokenizerKey} (streaming)`);
    fs.mkdirSync("checkpoints", { recursive: true });
    const encoded = encodeTextFileToTokenFile({
      inputPath: dataPath,
      outputPath: encodedPath,
      tokenizer,
      maxBytes: dataLimitBytes
    });
    fs.writeFileSync(
      encodedMetaPath,
      JSON.stringify({
        tokenizerKey,
        encoding: config.tokenizer.encoding,
        vocabSize,
        tokenCount: encoded.tokenCount,
        dataLimitBytes,
        sourceFileSize: dataFileSize,
        sourceFileMtimeMs: dataFileMtimeMs,
        encodedBytesRead: encoded.bytesRead
      })
    );
    console.log(`[tokenizer] encoded tokens=${encoded.tokenCount}`);
  } else {
    console.log("[tokenizer] loading encoded tokens");
  }
  const tokenFileSize = fs.statSync(encodedPath).size;
  tokenCount = Math.floor(tokenFileSize / 4);
  console.log(`[tokenizer] token_count=${tokenCount}`);
}

const tape = new Tape();
const modelConfig = {
  vocabSize,
  contextLength: config.model.contextLength,
  embedDim: config.model.embedDim,
  numHeads: config.model.numHeads,
  numLayers: config.model.numLayers,
  dropout: overfit ? 0 : config.model.dropout,
};
const checkpointPath = `checkpoints/${datasetStem}.mattgpt.json`;
const bestCheckpointPath = `${checkpointPath}.best`;
const checkpointLoadPath =
  inferMode && useBestCheckpoint && fs.existsSync(bestCheckpointPath)
    ? bestCheckpointPath
    : checkpointPath;
if (inferMode && useBestCheckpoint && !fs.existsSync(bestCheckpointPath)) {
  console.warn(
    `[setup] requested --best but no best checkpoint found at ${bestCheckpointPath}; using latest checkpoint`
  );
}
let model: MattGPT;
let trainerState: TrainerCheckpointState | null = null;
try {
  const loaded = loadModelCheckpoint(checkpointLoadPath, modelConfig, tape, {
    requireMatch: inferMode,
    ignoreDropout: inferMode,
  });
  if (loaded) {
    model = loaded.model;
    trainerState = loaded.trainerState;
    console.log(`[setup] loaded model checkpoint (${checkpointLoadPath})`);
  } else {
    if (inferMode) {
      throw new Error("No checkpoint found for inference mode.");
    }
    console.log("[setup] checkpoint config mismatch, starting fresh");
    model = new MattGPT({ ...modelConfig, tape });
  }
} catch (err) {
  if (inferMode) {
    throw err;
  }
  console.warn("[setup] failed to load checkpoint, starting fresh");
  model = new MattGPT({ ...modelConfig, tape });
}
model.train();
console.log("[setup] model initialized");
if (overfit) {
  console.log("[setup] overfit mode enabled");
}

const prompt = config.train.prompt;
const maxNewTokens = config.train.maxNewTokens;

const optimizer = new AdamW({
  lr: config.optimizer.lr,
  beta1: config.optimizer.beta1,
  beta2: config.optimizer.beta2,
  eps: config.optimizer.eps,
  weightDecay: config.optimizer.weightDecay,
});
model.setOptimizer(optimizer);

let gradAccumSteps = Math.max(
  1,
  Number(
    process.env.GRAD_ACCUM_STEPS ??
      config.train.gradAccumSteps ??
      1
  )
);
let gradClipNormRaw = Number(
  process.env.GRAD_CLIP_NORM ?? config.train.gradClipNorm ?? 1
);
let gradClipNorm =
  Number.isFinite(gradClipNormRaw) && gradClipNormRaw > 0
    ? gradClipNormRaw
    : null;
let lrBase = config.optimizer.lr;
let lrWarmupSteps = config.optimizer.warmupSteps;
let lrMaxSteps = config.optimizer.maxSteps;
let startStep = 0;
let tokensSeen = 0;
let bestValLoss: number | null = null;
let bestValStep: number | null = null;

if (trainerState && !inferMode) {
  if (process.env.GRAD_ACCUM_STEPS === undefined) {
    gradAccumSteps = Math.max(1, trainerState.gradAccumSteps ?? gradAccumSteps);
  }
  if (process.env.GRAD_CLIP_NORM === undefined) {
    gradClipNorm = trainerState.gradClipNorm ?? gradClipNorm;
  }
  startStep = Math.max(0, trainerState.globalStep ?? 0);
  tokensSeen = Math.max(0, trainerState.tokensSeen ?? 0);
  bestValLoss = trainerState.bestValLoss ?? null;
  bestValStep = trainerState.bestValStep ?? null;
  if (trainerState.optimizer) {
    try {
      optimizer.loadState(trainerState.optimizer, model.parameters());
      console.log(
        `[setup] restored optimizer state step=${trainerState.globalStep}`
      );
      if (optimizer.stepNum() !== startStep) {
        console.warn(
          `[setup] optimizer step (${optimizer.stepNum()}) does not match global step (${startStep}); resume may not be exact`
        );
      }
    } catch (err) {
      console.warn(
        `[setup] failed to restore optimizer state: ${
          err instanceof Error ? err.message : String(err)
        }`
      );
    }
  } else if (startStep > 0) {
    console.log(
      `[setup] restored trainer progress step=${startStep} tokens_seen=${tokensSeen} (without optimizer moments)`
    );
  }
  if (trainerState.scheduler) {
    lrBase = trainerState.scheduler.baseLr;
    lrWarmupSteps = trainerState.scheduler.warmupSteps;
    lrMaxSteps = trainerState.scheduler.maxSteps;
    console.log(
      `[setup] restored scheduler state base_lr=${lrBase} warmup_steps=${lrWarmupSteps} max_steps=${lrMaxSteps}`
    );
  }
}
if (startStep >= maxSteps && !inferMode) {
  console.log(
    `[setup] resume step ${startStep} is >= max steps ${maxSteps}; no further training updates will run`
  );
}

if (inferMode) {
  runInference(model, tokenizer, {
    promptArg,
    prompt,
    maxNewTokens,
    contextLength: config.model.contextLength,
    vocabSize,
    sampling: {
      temperature: inferTemperature,
      topK: inferTopK,
      topP: inferTopP,
      repetitionPenalty: inferRepetitionPenalty,
      noRepeatNgramSize: inferNoRepeatNgram
    }
  });
} else {
  runTraining(model, tokenizer, {
    dataPath: encodedPath,
    dataTokenCount: tokenCount,
    valSplit: config.data.valSplit,
    valEvery: config.train.valEvery,
    valBatches: config.train.valBatches,
    contextLength: config.model.contextLength,
    batchSize: config.train.batchSize,
    vocabSize,
    maxSteps,
    logEvery,
    sampleEvery,
    saveEvery: config.train.saveEvery,
    prompt,
    maxNewTokens,
    checkpointPath,
    debugStats,
    overfit,
    optimizer,
    tape,
    lrWarmupSteps,
    lrMaxSteps,
    lrBase,
    gradAccumSteps,
    gradClipNorm,
    startStep,
    tokensSeen,
    bestValLoss,
    bestValStep,
    bestCheckpointPath
  });
}
