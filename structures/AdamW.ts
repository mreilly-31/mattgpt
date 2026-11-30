import { Tensor } from "./Tensor";
import { WasmMatmul } from "./WasmMatmul";

type AdamWState = {
  m: Float32Array;
  v: Float32Array;
};

export type AdamWOptions = {
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
};

export type AdamWSerializedState = {
  options: AdamWOptions;
  beta1Pow: number;
  beta2Pow: number;
  stepCount: number;
  moments: {
    m: number[];
    v: number[];
  }[];
};

export class AdamW {
  private state = new WeakMap<Tensor, AdamWState>();
  private beta1Pow = 1;
  private beta2Pow = 1;
  private stepCount = 0;

  constructor(private options: AdamWOptions) {}

  setLearningRate(lr: number): void {
    this.options = { ...this.options, lr };
  }

  getLearningRate(): number {
    return this.options.lr;
  }

  stepNum(): number {
    return this.stepCount;
  }

  getOptions(): AdamWOptions {
    return { ...this.options };
  }

  getState(params: Tensor[]): AdamWSerializedState {
    const moments = params.map((param) => {
      const state = this.state.get(param);
      if (!state) {
        return {
          m: new Array(param.size).fill(0),
          v: new Array(param.size).fill(0)
        };
      }
      return {
        m: Array.from(state.m),
        v: Array.from(state.v)
      };
    });
    return {
      options: { ...this.options },
      beta1Pow: this.beta1Pow,
      beta2Pow: this.beta2Pow,
      stepCount: this.stepCount,
      moments
    };
  }

  loadState(state: AdamWSerializedState, params: Tensor[]): void {
    if (state.moments.length !== params.length) {
      throw new Error(
        `AdamW state moments length ${state.moments.length} does not match parameter count ${params.length}`
      );
    }
    this.options = { ...state.options };
    this.beta1Pow = state.beta1Pow;
    this.beta2Pow = state.beta2Pow;
    this.stepCount = state.stepCount;
    for (let i = 0; i < params.length; i++) {
      const param = params[i];
      const saved = state.moments[i];
      if (saved.m.length !== param.size || saved.v.length !== param.size) {
        throw new Error(
          `AdamW state moment shape mismatch for param ${i}: expected ${param.size}`
        );
      }
      this.state.set(param, {
        m: Float32Array.from(saved.m),
        v: Float32Array.from(saved.v)
      });
    }
  }

  step(params: Tensor[]): void {
    this.stepCount += 1;
    this.beta1Pow *= this.options.beta1;
    this.beta2Pow *= this.options.beta2;
    const biasCorrection1 = 1 - this.beta1Pow;
    const biasCorrection2 = 1 - this.beta2Pow;
    const useWasm = process.env.WASM_ADAMW !== "0";

    for (const param of params) {
      const paramWeightDecay =
        param.shape.length >= 2 ? this.options.weightDecay : 0;
      let state = this.state.get(param);
      if (!state) {
        state = {
          m: new Float32Array(param.size),
          v: new Float32Array(param.size)
        };
        this.state.set(param, state);
      }
      if (useWasm) {
        const wasm = WasmMatmul.get();
        if (!wasm) {
          throw new Error("WASM AdamW requested but not initialized.");
        }
        wasm.adamwStep(
          param.data,
          param.grad,
          state.m,
          state.v,
          this.options.lr,
          this.options.beta1,
          this.options.beta2,
          this.options.eps,
          paramWeightDecay,
          biasCorrection1,
          biasCorrection2
        );
        continue;
      }
      for (let i = 0; i < param.size; i++) {
        const grad = param.grad[i];
        const m = (state.m[i] =
          this.options.beta1 * state.m[i] + (1 - this.options.beta1) * grad);
        const v = (state.v[i] =
          this.options.beta2 * state.v[i] + (1 - this.options.beta2) * grad * grad);
        const mHat = m / biasCorrection1;
        const vHat = v / biasCorrection2;
        const update = mHat / (Math.sqrt(vHat) + this.options.eps);
        param.data[i] -=
          this.options.lr * (update + paramWeightDecay * param.data[i]);
      }
    }
  }
}
