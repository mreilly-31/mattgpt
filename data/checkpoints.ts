import fs from "node:fs";
import { MattGPT, Tape } from "../structures";
import type { AdamWSerializedState } from "../structures/AdamW";
import type { MattGPTConfig, MattGPTState } from "../structures/MattGPT";

type Checkpoint = {
  model: MattGPTState;
  tokenizer: unknown;
  trainer?: TrainerCheckpointState;
  savedAt?: string;
};

type LrSchedulerState = {
  type: "cosine_warmup";
  baseLr: number;
  warmupSteps: number;
  maxSteps: number;
  lastStep: number;
  lastLr: number;
};

export type TrainerCheckpointState = {
  globalStep: number;
  tokensSeen: number;
  bestValLoss: number | null;
  bestValStep: number | null;
  gradAccumSteps: number;
  gradClipNorm: number | null;
  scheduler: LrSchedulerState;
  optimizer?: AdamWSerializedState;
};

export type LoadedModelCheckpoint = {
  model: MattGPT;
  tokenizerState: unknown;
  trainerState: TrainerCheckpointState | null;
};

const modelConfigMatches = (
  saved: MattGPTConfig | undefined,
  current: MattGPTConfig
): boolean => {
  if (!saved) return false;
  return (
    saved.vocabSize === current.vocabSize &&
    saved.contextLength === current.contextLength &&
    saved.embedDim === current.embedDim &&
    saved.numHeads === current.numHeads &&
    saved.numLayers === current.numLayers &&
    saved.dropout === current.dropout
  );
};

export const loadModelCheckpoint = (
  checkpointPath: string,
  modelConfig: MattGPTConfig,
  tape?: Tape,
  opts?: { requireMatch?: boolean }
): LoadedModelCheckpoint | null => {
  if (!fs.existsSync(checkpointPath)) {
    return null;
  }
  const raw = fs.readFileSync(checkpointPath, "utf8");
  const checkpoint = JSON.parse(raw) as Checkpoint;
  const savedConfig = checkpoint?.model?.config;
  if (!modelConfigMatches(savedConfig, modelConfig)) {
    if (opts?.requireMatch) {
      throw new Error("Checkpoint config mismatch.");
    }
    return null;
  }
  return {
    model: MattGPT.fromState(checkpoint.model, tape),
    tokenizerState: checkpoint.tokenizer,
    trainerState: checkpoint.trainer ?? null
  };
};

export const saveModelCheckpoint = (
  checkpointPath: string,
  model: MattGPT,
  tokenizerState: unknown,
  trainerState?: TrainerCheckpointState
): void => {
  const checkpoint: Checkpoint = {
    model: model.getState(),
    tokenizer: tokenizerState,
    trainer: trainerState,
    savedAt: new Date().toISOString()
  };
  fs.mkdirSync("checkpoints", { recursive: true });
  try {
    fs.writeFileSync(checkpointPath, JSON.stringify(checkpoint));
  } catch (err) {
    const isRange = err instanceof RangeError;
    const hasOptimizerState = Boolean(checkpoint.trainer?.optimizer);
    if (isRange && hasOptimizerState) {
      console.warn(
        `[checkpoint] checkpoint too large for JSON with optimizer state; retrying without optimizer at ${checkpointPath}`
      );
      const slimCheckpoint: Checkpoint = {
        ...checkpoint,
        trainer: checkpoint.trainer
          ? { ...checkpoint.trainer, optimizer: undefined }
          : undefined
      };
      fs.writeFileSync(checkpointPath, JSON.stringify(slimCheckpoint));
      return;
    }
    throw err;
  }
};
