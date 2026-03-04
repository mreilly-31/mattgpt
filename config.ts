export const config = {
  data: {
    path: "ultrachat.txt",
    maxBytes: 0,
    valSplit: 0.02
  },
  tokenizer: {
    encoding: "gpt2"
  },
  model: {
    vocabSize: 256,
    contextLength: 256,
    embedDim: 128,
    numHeads: 4,
    numLayers: 4,
    dropout: 0.05
  },
  train: {
    batchSize: 8,
    gradAccumSteps: 4,
    gradClipNorm: 1.0,
    baseSteps: 20000,
    saveEvery: 500,
    logEvery: 500,
    sampleEvery: 0,
    valEvery: 500,
    valBatches: 20,
    prompt: "To be, or not to be",
    maxNewTokens: 50
  },
  optimizer: {
    lr: 1e-3,
    beta1: 0.9,
    beta2: 0.999,
    eps: 1e-8,
    weightDecay: 0.05,
    warmupSteps: 1000,
    maxSteps: 20000
  }
};
