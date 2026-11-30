export const config = {
  data: {
    path: "shakespeare.txt",
    maxBytes: 0,
    valSplit: 0.1
  },
  tokenizer: {
    type: "byte" as "byte" | "tiktoken",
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
    gradAccumSteps: 2,
    gradClipNorm: 1.0,
    baseSteps: 1000,
    saveEvery: 200,
    logEvery: 25,
    sampleEvery: 100,
    valEvery: 100,
    valBatches: 10,
    prompt: "ROMEO:\n",
    maxNewTokens: 200
  },
  optimizer: {
    lr: 3e-3,
    beta1: 0.9,
    beta2: 0.999,
    eps: 1e-8,
    weightDecay: 0.05,
    warmupSteps: 50,
    maxSteps: 1000
  }
};
