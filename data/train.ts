import { TokenFileDataLoader } from "./TokenFileDataLoader";
import { greedySample } from "./greedySample";
import {
  saveModelCheckpoint,
  type TrainerCheckpointState
} from "./checkpoints";
import { crossEntropy } from "../matt-torch";
import { AdamW, MattGPT, Tape } from "../structures";
import type { Tokenizer } from "../tokenizers/Tokenizer";

type TrainOptions = {
  dataPath: string;
  dataTokenCount: number;
  valSplit: number;
  valEvery: number;
  valBatches: number;
  contextLength: number;
  batchSize: number;
  vocabSize: number;
  maxSteps: number;
  logEvery: number;
  sampleEvery: number;
  saveEvery: number;
  prompt: string;
  maxNewTokens: number;
  checkpointPath: string;
  debugStats: boolean;
  overfit: boolean;
  optimizer: AdamW;
  tape: Tape;
  lrWarmupSteps: number;
  lrMaxSteps: number;
  lrBase: number;
  gradAccumSteps: number;
  gradClipNorm: number | null;
  startStep: number;
  tokensSeen: number;
  bestValLoss: number | null;
  bestValStep: number | null;
  bestCheckpointPath: string;
};

const stats = (values: Float32Array | number[]) => {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumAbs = 0;
  for (let i = 0; i < values.length; i++) {
    const val = values[i];
    if (val < min) min = val;
    if (val > max) max = val;
    sum += val;
    sumAbs += Math.abs(val);
  }
  const mean = values.length ? sum / values.length : 0;
  const meanAbs = values.length ? sumAbs / values.length : 0;
  return { min, max, mean, meanAbs };
};

const nowMs = (): number => Number(process.hrtime.bigint()) / 1e6;

const safePerplexity = (loss: number): number =>
  Math.exp(Math.min(20, Math.max(-20, loss)));

const gradL2Norm = (params: ReturnType<MattGPT["parameters"]>): number => {
  let sumSq = 0;
  for (const param of params) {
    for (let i = 0; i < param.grad.length; i++) {
      const grad = param.grad[i];
      sumSq += grad * grad;
    }
  }
  return Math.sqrt(sumSq);
};

const scaleGradients = (
  params: ReturnType<MattGPT["parameters"]>,
  scale: number
): void => {
  if (scale === 1) return;
  for (const param of params) {
    for (let i = 0; i < param.grad.length; i++) {
      param.grad[i] *= scale;
    }
  }
};

const lrSchedule = (
  step: number,
  baseLr: number,
  warmupSteps: number,
  maxSteps: number,
  minLrRatio = 0.1
): number => {
  if (maxSteps <= 0) return baseLr;
  if (step < warmupSteps) {
    const denom = Math.max(1, warmupSteps);
    return baseLr * (step + 1) / denom;
  }
  const progress = Math.min(
    1,
    Math.max(0, (step - warmupSteps) / Math.max(1, maxSteps - warmupSteps))
  );
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  const minLr = baseLr * minLrRatio;
  return minLr + (baseLr - minLr) * cosine;
};

export const runTraining = (
  model: MattGPT,
  tokenizer: Tokenizer,
  options: TrainOptions
): void => {
  const doProfile = process.env.PROFILE_TRAIN === "1";
  let profileBatchMs = 0;
  let profileForwardMs = 0;
  let profileLossMs = 0;
  let profileBackwardMs = 0;
  let profileStepMs = 0;
  console.log("[train] starting");
  const minSplitTokens = options.contextLength + 1;
  if (options.dataTokenCount < minSplitTokens) {
    throw new Error(
      `Dataset token count (${options.dataTokenCount}) is smaller than contextLength + 1 (${minSplitTokens}).`
    );
  }
  const canSplitVal =
    options.valSplit > 0 && options.dataTokenCount >= minSplitTokens * 2;
  const valTokens = canSplitVal
    ? Math.min(
        options.dataTokenCount - minSplitTokens,
        Math.max(
          minSplitTokens,
          Math.floor(options.dataTokenCount * options.valSplit)
        )
      )
    : 0;
  const trainTokens = options.dataTokenCount - valTokens;
  const trainLoader = new TokenFileDataLoader(
    options.dataPath,
    options.dataTokenCount,
    options.contextLength,
    options.batchSize,
    0,
    trainTokens
  );
  const valLoader = canSplitVal
    ? new TokenFileDataLoader(
        options.dataPath,
        options.dataTokenCount,
        options.contextLength,
        options.batchSize,
        trainTokens,
        options.dataTokenCount
      )
    : null;
  const params = model.parameters();
  const saveOptimizerState = process.env.SAVE_OPTIMIZER_STATE === "1";
  const numParams = params.reduce((acc, cur) => acc + cur.size, 0);
  console.log(`[train] parameters=${numParams}`);
  console.log(
    `[train] checkpoint_optimizer_state=${saveOptimizerState ? "on" : "off"}`
  );
  const microBatchTokens = options.batchSize * options.contextLength;
  const effectiveBatchTokens = microBatchTokens * options.gradAccumSteps;
  console.log(
    `[train] grad_accum_steps=${options.gradAccumSteps} effective_batch_tokens=${effectiveBatchTokens} grad_clip_norm=${options.gradClipNorm ?? "off"}`
  );
  if (options.startStep > 0) {
    console.log(
      `[train] resuming from step=${options.startStep} optimizer_step=${options.optimizer.stepNum()} tokens_seen=${options.tokensSeen}`
    );
  }
  const startTime = nowMs();
  const initialRunTokensSeen = options.tokensSeen;
  let tokensSeen = options.tokensSeen;
  let bestValLoss = options.bestValLoss;
  let bestValStep = options.bestValStep;
  let stepTimeMs = 0;
  let nextStep = options.startStep;
  let lastLr = options.optimizer.getLearningRate();
  let lastTrainLoss = Number.NaN;
  let lastGradNorm = Number.NaN;
  const buildTrainerState = (currentStep: number): TrainerCheckpointState => ({
    globalStep: currentStep,
    tokensSeen,
    bestValLoss,
    bestValStep,
    gradAccumSteps: options.gradAccumSteps,
    gradClipNorm: options.gradClipNorm,
    scheduler: {
      type: "cosine_warmup",
      baseLr: options.lrBase,
      warmupSteps: options.lrWarmupSteps,
      maxSteps: options.lrMaxSteps,
      lastStep: Math.max(-1, currentStep - 1),
      lastLr
    },
    optimizer: saveOptimizerState
      ? options.optimizer.getState(params)
      : undefined
  });
  try {
    for (let step = options.startStep; step < options.maxSteps; step++) {
      const stepStart = nowMs();
      const currentLr = lrSchedule(
        step,
        options.lrBase,
        options.lrWarmupSteps,
        options.lrMaxSteps
      );
      lastLr = currentLr;
      options.optimizer.setLearningRate(currentLr);

      params.forEach((p) => p.zeroGrad());
      let lossSum = 0;
      let flatLogits = null;
      let flatTargets = null;
      for (let accum = 0; accum < options.gradAccumSteps; accum++) {
        const batchStart = doProfile ? nowMs() : 0;
        const { inputs, targets } = trainLoader.nextBatch(
          options.overfit ? 0 : undefined
        );
        tokensSeen += microBatchTokens;
        if (doProfile) {
          profileBatchMs += nowMs() - batchStart;
        }
        options.tape.clear();
        const forwardStart = doProfile ? nowMs() : 0;
        const logits = model.forward(inputs);
        flatLogits = logits.view([
          options.batchSize * options.contextLength,
          options.vocabSize
        ]);
        flatTargets = targets.view([
          options.batchSize * options.contextLength
        ]);
        const lossStart = doProfile ? nowMs() : 0;
        const loss = crossEntropy(flatLogits, flatTargets);
        if (doProfile) {
          profileLossMs += nowMs() - lossStart;
        }
        if (doProfile) {
          profileForwardMs += nowMs() - forwardStart;
        }
        lossSum += loss.data[0];
        const scaledLoss =
          options.gradAccumSteps > 1
            ? loss.mulScalar(1 / options.gradAccumSteps)
            : loss;
        const backwardStart = doProfile ? nowMs() : 0;
        scaledLoss.backward();
        if (doProfile) {
          profileBackwardMs += nowMs() - backwardStart;
        }
      }
      lastTrainLoss = lossSum / options.gradAccumSteps;

      const unclippedGradNorm = gradL2Norm(params);
      let gradScale = 1;
      if (
        options.gradClipNorm !== null &&
        Number.isFinite(options.gradClipNorm) &&
        options.gradClipNorm > 0 &&
        unclippedGradNorm > options.gradClipNorm
      ) {
        gradScale = options.gradClipNorm / Math.max(1e-12, unclippedGradNorm);
        scaleGradients(params, gradScale);
      }
      lastGradNorm = unclippedGradNorm;

      const stepOptStart = doProfile ? nowMs() : 0;
      options.optimizer.step(params);
      if (doProfile) {
        profileStepMs += nowMs() - stepOptStart;
      }
      nextStep = step + 1;

      stepTimeMs += nowMs() - stepStart;
      if (step % options.logEvery === 0) {
        const localStep = step - options.startStep + 1;
        const avgStepMs = stepTimeMs / Math.max(1, localStep);
        const elapsedMs = nowMs() - startTime;
        const runElapsedSeconds = Math.max(1e-6, elapsedMs / 1000);
        const runTokensSeen = tokensSeen - initialRunTokensSeen;
        const tokensPerSecond = runTokensSeen / runElapsedSeconds;
        const trainPpl = safePerplexity(lastTrainLoss);
        console.log(
          `[train] step=${step} loss=${lastTrainLoss.toFixed(4)} ppl=${trainPpl.toFixed(2)} lr=${currentLr.toExponential(2)} grad_norm=${lastGradNorm.toFixed(4)} avg_step_ms=${avgStepMs.toFixed(2)} elapsed_s=${(elapsedMs / 1000).toFixed(1)} tokens_seen=${tokensSeen} tok_per_s=${tokensPerSecond.toFixed(0)}`
        );
        if (doProfile) {
          const denom = Math.max(1, localStep);
          const avgBatch = profileBatchMs / denom;
          const avgForward = profileForwardMs / denom;
          const avgLoss = profileLossMs / denom;
          const avgBackward = profileBackwardMs / denom;
          const avgOpt = profileStepMs / denom;
          console.log(
            `[profile] train avg batch=${avgBatch.toFixed(3)}ms forward=${avgForward.toFixed(3)}ms loss=${avgLoss.toFixed(3)}ms backward=${avgBackward.toFixed(3)}ms step=${avgOpt.toFixed(3)}ms`
          );
        }
        if (options.debugStats && flatLogits && flatTargets) {
          const logitStats = stats(flatLogits.data);
          const gradStats = stats(params[0].grad);
          console.log(
            `[stats] logits min=${logitStats.min.toFixed(4)} max=${logitStats.max.toFixed(4)} mean=${logitStats.mean.toFixed(4)} meanAbs=${logitStats.meanAbs.toFixed(4)} grad0_meanAbs=${gradStats.meanAbs.toFixed(6)}`
          );
          if (step === options.startStep) {
            const targetStats = stats(flatTargets.data);
            console.log(
              `[stats] targets min=${targetStats.min.toFixed(0)} max=${targetStats.max.toFixed(0)}`
            );
          }
        }
      }
      if (
        valLoader &&
        options.valEvery > 0 &&
        step > 0 &&
        step % options.valEvery === 0
      ) {
        model.eval();
        let valLoss = 0;
        options.tape.noGrad(() => {
          for (let i = 0; i < options.valBatches; i++) {
            const { inputs: vInputs, targets: vTargets } = valLoader.nextBatch();
            const vLogits = model.forward(vInputs);
            const vFlatLogits = vLogits.view([
              options.batchSize * options.contextLength,
              options.vocabSize
            ]);
            const vFlatTargets = vTargets.view([
              options.batchSize * options.contextLength
            ]);
            const vLoss = crossEntropy(vFlatLogits, vFlatTargets);
            valLoss += vLoss.data[0];
          }
        });
        valLoss /= Math.max(1, options.valBatches);
        const valPpl = safePerplexity(valLoss);
        console.log(
          `[val] step=${step} loss=${valLoss.toFixed(4)} ppl=${valPpl.toFixed(2)}`
        );
        if (bestValLoss === null || valLoss < bestValLoss) {
          bestValLoss = valLoss;
          bestValStep = step;
          saveModelCheckpoint(
            options.bestCheckpointPath,
            model,
            tokenizer.getState(),
            buildTrainerState(nextStep)
          );
          console.log(
            `[val] best checkpoint saved step=${step} loss=${valLoss.toFixed(4)} path=${options.bestCheckpointPath}`
          );
        }
        model.train();
      }
      if (
        !options.overfit &&
        options.sampleEvery > 0 &&
        step > 0 &&
        step % options.sampleEvery === 0
      ) {
        const sample = greedySample(
          model,
          tokenizer,
          options.prompt,
          options.maxNewTokens,
          options.contextLength,
          options.vocabSize,
          true
        );
        console.log("[infer] sample:");
        console.log(sample);
      }
      if (options.saveEvery > 0 && step > 0 && step % options.saveEvery === 0) {
        saveModelCheckpoint(
          options.checkpointPath,
          model,
          tokenizer.getState(),
          buildTrainerState(nextStep)
        );
        console.log(`[train] checkpoint saved step=${step}`);
      }
    }
  } finally {
    trainLoader.close();
    valLoader?.close();
  }

  console.log("[train] done, saving checkpoint");
  saveModelCheckpoint(
    options.checkpointPath,
    model,
    tokenizer.getState(),
    buildTrainerState(nextStep)
  );

  console.log("[infer] running greedy sampling");
  const generated = greedySample(
    model,
    tokenizer,
    options.prompt,
    options.maxNewTokens,
    options.contextLength,
    options.vocabSize,
    false
  );
  console.log("[infer] output:");
  console.log(generated);
};
