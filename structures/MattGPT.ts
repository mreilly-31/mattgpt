import { randomNormal } from "../matt-torch";
import { LayerNorm } from "./LayerNorm";
import { ModelComponent } from "./ModelComponent";
import { Tape, Tensor } from "./Tensor";
import {
  TransformerBlock,
  type TransformerBlockCache,
  type TransformerBlockConfig
} from "./TransformerBlock";

export type MattGPTConfig = {
  vocabSize: number;
  contextLength: number;
  embedDim: number;
  numHeads: number;
  numLayers: number;
  dropout: number;
  tape?: Tape;
};

type TensorState = {
  shape: number[];
  data: number[];
};

export type MattGPTState = {
  config: Omit<MattGPTConfig, "tape">;
  tensors: TensorState[];
};

export type MattGPTCache = {
  layerCaches: TransformerBlockCache[];
  tokenCount: number;
};

export class MattGPT extends ModelComponent {
  private vocabSize: number;
  private contextLength: number;
  private embedDim: number;
  private numHeads: number;
  private numLayers: number;
  private dropout: number;
  private tokenEmbedding: Tensor;
  private positionEmbedding: Tensor;
  private blocks: TransformerBlock[];
  private lnFinal: LayerNorm;
  private head: Tensor;
  private optimizer?: { step: (params: Tensor[]) => void };
  private profileCalls = 0;
  private profileEmbedMs = 0;
  private profileBlockMs: number[] = [];
  private profileLnMs = 0;
  private profileHeadMs = 0;

  constructor(config: MattGPTConfig) {
    super();
    this.vocabSize = config.vocabSize;
    this.contextLength = config.contextLength;
    this.embedDim = config.embedDim;
    this.numHeads = config.numHeads;
    this.numLayers = config.numLayers;
    this.dropout = config.dropout;

    if (!Number.isFinite(this.vocabSize) || this.vocabSize <= 0) {
      throw new Error(`Invalid vocabSize: ${this.vocabSize}`);
    }
    if (!Number.isFinite(this.embedDim) || this.embedDim <= 0) {
      throw new Error(`Invalid embedDim: ${this.embedDim}`);
    }

    const tokenCount = this.vocabSize * this.embedDim;
    const posCount = this.contextLength * this.embedDim;
    const headCount = this.embedDim * this.vocabSize;
    if (
      !Number.isFinite(tokenCount) ||
      !Number.isFinite(posCount) ||
      !Number.isFinite(headCount)
    ) {
      throw new Error("Invalid tensor size for embeddings.");
    }

    const initStd = 0.02;
    const tokenData = new Float32Array(tokenCount);
    for (let i = 0; i < tokenCount; i++) {
      tokenData[i] = randomNormal() * initStd;
    }
    const posData = new Float32Array(posCount);
    for (let i = 0; i < posCount; i++) {
      posData[i] = randomNormal() * initStd;
    }
    const headData = new Float32Array(headCount);
    for (let i = 0; i < headCount; i++) {
      headData[i] = randomNormal() * initStd;
    }

    const tape = config.tape;
    this.tokenEmbedding = Tensor.fromArray(
      [this.vocabSize, this.embedDim],
      tokenData,
      true,
      tape
    );
    this.positionEmbedding = Tensor.fromArray(
      [this.contextLength, this.embedDim],
      posData,
      true,
      tape
    );

    const blockConfig: TransformerBlockConfig = {
      embedDim: this.embedDim,
      numHeads: this.numHeads,
      contextLength: this.contextLength,
      dropout: this.dropout,
      numLayers: this.numLayers,
      tape
    };
    this.blocks = new Array(this.numLayers)
      .fill(0)
      .map(() => new TransformerBlock(blockConfig));
    this.lnFinal = new LayerNorm(this.embedDim, 1e-5, tape);
    this.head = Tensor.fromArray(
      [this.embedDim, this.vocabSize],
      headData,
      true,
      tape
    );
  }

  setOptimizer(optimizer: { step: (params: Tensor[]) => void }): void {
    this.optimizer = optimizer;
  }

  step(): void {
    if (!this.optimizer) {
      // silently exit for now
      return;
    }
    this.optimizer.step(this.parameters());
  }

  private buildPositionIndices(start: number, count: number): Tensor {
    const data = new Array(count);
    for (let i = 0; i < count; i++) {
      data[i] = start + i;
    }
    return Tensor.fromArray([count], data);
  }

  forward(idx: Tensor): Tensor {
    const doProfile = process.env.PROFILE_LAYERS === "1";
    const profileEvery = Math.max(
      1,
      Number(process.env.PROFILE_LAYERS_EVERY ?? 50)
    );
    const profileStart = doProfile ? process.hrtime.bigint() : 0n;
    if (idx.shape.length !== 2) {
      throw new Error("MattGPT.forward expects [batch, time] token indices");
    }
    const [batch, time] = idx.shape;
    if (time > this.contextLength) {
      throw new Error("Sequence length exceeds context length");
    }

    let t0 = 0n;
    if (doProfile) {
      if (this.profileBlockMs.length !== this.blocks.length) {
        this.profileBlockMs = new Array(this.blocks.length).fill(0);
      }
      t0 = process.hrtime.bigint();
    }
    const tokenEmb = this.tokenEmbedding.gather(0, idx);
    const posData = new Array(time);
    for (let i = 0; i < time; i++) {
      posData[i] = i;
    }
    const posIndices = Tensor.fromArray([time], posData);
    const posEmb = this.positionEmbedding
      .gather(0, posIndices)
      .view([1, time, this.embedDim]);

    let x = tokenEmb.add(posEmb);
    if (doProfile) {
      const t1 = process.hrtime.bigint();
      this.profileEmbedMs += Number(t1 - t0) / 1e6;
      t0 = t1;
    }
    for (const block of this.blocks) {
      x = block.forward(x);
      if (doProfile) {
        const t1 = process.hrtime.bigint();
        const idx = this.blocks.indexOf(block);
        if (idx !== -1) {
          this.profileBlockMs[idx] += Number(t1 - t0) / 1e6;
        }
        t0 = t1;
      }
    }
    x = this.lnFinal.forward(x);
    if (doProfile) {
      const t1 = process.hrtime.bigint();
      this.profileLnMs += Number(t1 - t0) / 1e6;
      t0 = t1;
    }

    const flat = x.view([batch * time, this.embedDim]);
    const logits = flat.matmul(this.head).view([batch, time, this.vocabSize]);
    if (doProfile) {
      const t1 = process.hrtime.bigint();
      this.profileHeadMs += Number(t1 - t0) / 1e6;
      this.profileCalls += 1;
      if (this.profileCalls % profileEvery === 0) {
        const avgEmbed = this.profileEmbedMs / this.profileCalls;
        const avgLn = this.profileLnMs / this.profileCalls;
        const avgHead = this.profileHeadMs / this.profileCalls;
        const blockParts = this.profileBlockMs
          .map((val, i) => `block${i}=${(val / this.profileCalls).toFixed(3)}ms`)
          .join(" ");
        console.log(
          `[profile] forward avg embed=${avgEmbed.toFixed(3)}ms ${blockParts} ln=${avgLn.toFixed(3)}ms head=${avgHead.toFixed(3)}ms`
        );
      }
    }
    return logits;
  }

  forwardWithCache(
    idx: Tensor,
    cache?: MattGPTCache
  ): { logits: Tensor; cache: MattGPTCache } {
    if (idx.shape.length !== 2) {
      throw new Error("MattGPT.forwardWithCache expects [batch, time] token indices");
    }
    const [batch, time] = idx.shape;
    if (time <= 0) {
      throw new Error("MattGPT.forwardWithCache expects time > 0");
    }
    if (time > this.contextLength) {
      throw new Error("Sequence length exceeds context length");
    }
    if (cache && cache.layerCaches.length !== this.blocks.length) {
      throw new Error("Cache layer count does not match model layers");
    }

    const maxPastTokens = Math.max(0, this.contextLength - time);
    const trimmedLayerCaches = cache
      ? cache.layerCaches.map((layerCache) => {
          const keyTokens = layerCache.attention.keys.shape[1];
          if (keyTokens <= maxPastTokens) {
            return layerCache;
          }
          const keepStart = keyTokens - maxPastTokens;
          return {
            attention: {
              keys: layerCache.attention.keys.slice(1, keepStart, keyTokens),
              values: layerCache.attention.values.slice(1, keepStart, keyTokens)
            }
          };
        })
      : undefined;

    const pastTokens = trimmedLayerCaches
      ? trimmedLayerCaches[0]?.attention.keys.shape[1] ?? 0
      : 0;

    const tokenEmb = this.tokenEmbedding.gather(0, idx);
    const posIndices = this.buildPositionIndices(pastTokens, time);
    const posEmb = this.positionEmbedding
      .gather(0, posIndices)
      .view([1, time, this.embedDim]);

    let x = tokenEmb.add(posEmb);
    const nextLayerCaches = new Array<TransformerBlockCache>(this.blocks.length);
    for (let layer = 0; layer < this.blocks.length; layer++) {
      const result = this.blocks[layer].forwardWithCache(
        x,
        trimmedLayerCaches?.[layer]
      );
      x = result.output;
      nextLayerCaches[layer] = result.cache;
    }
    x = this.lnFinal.forward(x);

    const flat = x.view([batch * time, this.embedDim]);
    const logits = flat.matmul(this.head).view([batch, time, this.vocabSize]);
    return {
      logits,
      cache: {
        layerCaches: nextLayerCaches,
        tokenCount: Math.min(this.contextLength, pastTokens + time)
      }
    };
  }

  getConfig(): Omit<MattGPTConfig, "tape"> {
    return {
      vocabSize: this.vocabSize,
      contextLength: this.contextLength,
      embedDim: this.embedDim,
      numHeads: this.numHeads,
      numLayers: this.numLayers,
      dropout: this.dropout
    };
  }

  getState(): MattGPTState {
    const config = this.getConfig();
    const tensors = this.parameters().map((tensor) => ({
      shape: [...tensor.shape],
      data: Array.from(tensor.data)
    }));
    return { config, tensors };
  }

  loadState(state: MattGPTState): void {
    const params = this.parameters();
    if (params.length !== state.tensors.length) {
      throw new Error(
        `State tensor count ${state.tensors.length} does not match model parameter count ${params.length}`
      );
    }
    for (let i = 0; i < params.length; i++) {
      const param = params[i];
      const saved = state.tensors[i];
      const shapeMatch =
        param.shape.length === saved.shape.length &&
        param.shape.every((dim, idx) => dim === saved.shape[idx]);
      if (!shapeMatch) {
        throw new Error(
          `State tensor ${i} has shape ${saved.shape}, expected ${param.shape}`
        );
      }
      if (saved.data.length !== param.size) {
        throw new Error(
          `State tensor ${i} has data length ${saved.data.length}, expected ${param.size}`
        );
      }
      param.data.set(saved.data);
    }
  }

  static fromState(state: MattGPTState, tape?: Tape): MattGPT {
    const model = new MattGPT({ ...state.config, tape });
    model.loadState(state);
    return model;
  }

  parameters(): Tensor[] {
    return [
      this.tokenEmbedding,
      this.positionEmbedding,
      this.head,
      ...this.blocks.flatMap((block) => block.parameters()),
      ...this.lnFinal.parameters()
    ];
  }

  train(): this {
    super.train();
    this.blocks.forEach((block) => block.train());
    this.lnFinal.train();
    return this;
  }

  eval(): this {
    super.eval();
    this.blocks.forEach((block) => block.eval());
    this.lnFinal.eval();
    return this;
  }
}
