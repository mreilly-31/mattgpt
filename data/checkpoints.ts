import fs from "node:fs";
import path from "node:path";
import { MattGPT, Tape } from "../structures";
import type { AdamWSerializedState } from "../structures/AdamW";
import type { MattGPTConfig, MattGPTState } from "../structures/MattGPT";

type BinaryTensorRef = {
  shape: number[];
  offset: number;
  length: number;
};

type Checkpoint = {
  format?: "json" | "binary-f32";
  weightsFile?: string;
  model: MattGPTState | { config: Omit<MattGPTConfig, "tape">; tensors: BinaryTensorRef[] };
  tokenizer: unknown;
  trainer?:
    | TrainerCheckpointState
    | (Omit<TrainerCheckpointState, "optimizer"> & {
        optimizer?: Omit<AdamWSerializedState, "moments"> & {
          moments: { mOffset: number; vOffset: number; length: number }[];
        };
      });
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
  current: MattGPTConfig,
  ignoreDropout = false
): boolean => {
  if (!saved) return false;
  return (
    saved.vocabSize === current.vocabSize &&
    saved.contextLength === current.contextLength &&
    saved.embedDim === current.embedDim &&
    saved.numHeads === current.numHeads &&
    saved.numLayers === current.numLayers &&
    (ignoreDropout || saved.dropout === current.dropout)
  );
};

export const loadModelCheckpoint = (
  checkpointPath: string,
  modelConfig: MattGPTConfig,
  tape?: Tape,
  opts?: { requireMatch?: boolean; ignoreDropout?: boolean }
): LoadedModelCheckpoint | null => {
  if (!fs.existsSync(checkpointPath)) {
    return null;
  }
  const raw = fs.readFileSync(checkpointPath, "utf8");
  const checkpoint = JSON.parse(raw) as Checkpoint;
  const savedConfig = checkpoint?.model?.config;
  if (!modelConfigMatches(savedConfig, modelConfig, opts?.ignoreDropout)) {
    if (opts?.requireMatch) {
      throw new Error("Checkpoint config mismatch.");
    }
    return null;
  }
  if (checkpoint.format === "binary-f32" && checkpoint.weightsFile) {
    const binPath = path.resolve(path.dirname(checkpointPath), checkpoint.weightsFile);
    const binBuf = fs.readFileSync(binPath);
    const f32 = new Float32Array(
      binBuf.buffer,
      binBuf.byteOffset,
      Math.floor(binBuf.byteLength / 4)
    );
    const binModel = checkpoint.model as {
      config: Omit<MattGPTConfig, "tape">;
      tensors: BinaryTensorRef[];
    };
    const model = new MattGPT({ ...binModel.config, tape });
    const params = model.parameters();
    if (params.length !== binModel.tensors.length) {
      throw new Error(
        `Checkpoint tensor count ${binModel.tensors.length} does not match model parameter count ${params.length}`
      );
    }
    for (let i = 0; i < params.length; i++) {
      const ref = binModel.tensors[i];
      params[i].data.set(f32.subarray(ref.offset, ref.offset + ref.length));
    }

    let trainerState: TrainerCheckpointState | null = null;
    if (checkpoint.trainer) {
      const rawTrainer = checkpoint.trainer as Omit<TrainerCheckpointState, "optimizer"> & {
        optimizer?: Omit<AdamWSerializedState, "moments"> & {
          moments: { mOffset: number; vOffset: number; length: number }[];
        };
      };
      trainerState = {
        ...rawTrainer,
        optimizer: rawTrainer.optimizer
          ? {
              options: rawTrainer.optimizer.options,
              beta1Pow: rawTrainer.optimizer.beta1Pow,
              beta2Pow: rawTrainer.optimizer.beta2Pow,
              stepCount: rawTrainer.optimizer.stepCount,
              moments: rawTrainer.optimizer.moments.map((mom) => ({
                m: Array.from(f32.subarray(mom.mOffset, mom.mOffset + mom.length)),
                v: Array.from(f32.subarray(mom.vOffset, mom.vOffset + mom.length))
              }))
            }
          : undefined
      };
    }

    return {
      model,
      tokenizerState: checkpoint.tokenizer,
      trainerState
    };
  }

  return {
    model: MattGPT.fromState(checkpoint.model as MattGPTState, tape),
    tokenizerState: checkpoint.tokenizer,
    trainerState: (checkpoint.trainer as TrainerCheckpointState | undefined) ?? null
  };
};

export const saveModelCheckpoint = (
  checkpointPath: string,
  model: MattGPT,
  tokenizerState: unknown,
  trainerState?: TrainerCheckpointState
): void => {
  const checkpointDir = path.dirname(checkpointPath);
  if (checkpointDir && checkpointDir !== ".") {
    fs.mkdirSync(checkpointDir, { recursive: true });
  }

  const params = model.parameters();
  const optMoments = trainerState?.optimizer?.moments ?? null;
  let totalFloats = 0;
  for (const p of params) totalFloats += p.size;
  if (optMoments) {
    for (const mom of optMoments) {
      totalFloats += mom.m.length + mom.v.length;
    }
  }

  const f32 = new Float32Array(totalFloats);
  let cursor = 0;
  const tensorRefs: BinaryTensorRef[] = params.map((p) => {
    const offset = cursor;
    f32.set(p.data, offset);
    cursor += p.size;
    return { shape: [...p.shape], offset, length: p.size };
  });

  let binTrainer: Checkpoint["trainer"] = undefined;
  if (trainerState) {
    if (trainerState.optimizer && optMoments) {
      const momentRefs = optMoments.map((mom) => {
        const mOffset = cursor;
        f32.set(mom.m, mOffset);
        cursor += mom.m.length;
        const vOffset = cursor;
        f32.set(mom.v, vOffset);
        cursor += mom.v.length;
        return { mOffset, vOffset, length: mom.m.length };
      });
      binTrainer = {
        ...trainerState,
        optimizer: {
          options: trainerState.optimizer.options,
          beta1Pow: trainerState.optimizer.beta1Pow,
          beta2Pow: trainerState.optimizer.beta2Pow,
          stepCount: trainerState.optimizer.stepCount,
          moments: momentRefs
        }
      };
    } else {
      binTrainer = { ...trainerState, optimizer: undefined };
    }
  }

  const weightsFilename = `${path.basename(checkpointPath)}.weights.bin`;
  const weightsPath = path.join(checkpointDir, weightsFilename);
  fs.writeFileSync(
    weightsPath,
    Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength)
  );

  const stateConfig = model.getConfig();
  const checkpoint: Checkpoint = {
    format: "binary-f32",
    weightsFile: weightsFilename,
    model: { config: stateConfig, tensors: tensorRefs },
    tokenizer: tokenizerState,
    trainer: binTrainer,
    savedAt: new Date().toISOString()
  };
  fs.writeFileSync(checkpointPath, JSON.stringify(checkpoint));
};
