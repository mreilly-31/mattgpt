type Shape = number[];

import { WasmMatmul } from "./WasmMatmul";

type TapeNode = {
  backward: () => void;
};

const MATMUL_PROFILE = process.env.PROFILE_MATMUL === "1";
const useWasmMatmul = () => process.env.WASM_MATMUL !== "0";
const useWasmLayerNorm = () => process.env.WASM_LAYERNORM !== "0";
const useWasmLinear = () => process.env.WASM_LINEAR !== "0";
let matmulCalls = 0;
let matmulTimeMs = 0;
const MATMUL_LOG_EVERY = 200;

export class Tape {
  private nodes: TapeNode[] = [];
  private enabled = true;

  isEnabled(): boolean {
    return this.enabled;
  }

  noGrad<T>(fn: () => T): T {
    const prev = this.enabled;
    this.enabled = false;
    try {
      return fn();
    } finally {
      this.enabled = prev;
    }
  }

  add(node: TapeNode): void {
    if (!this.enabled) return;
    this.nodes.push(node);
  }

  backward(): void {
    for (let i = this.nodes.length - 1; i >= 0; i--) {
      this.nodes[i].backward();
    }
  }

  clear(): void {
    this.nodes = [];
  }
}

const computeSize = (shape: Shape): number => {
  if (shape.length === 0) return 1;
  return shape.reduce((acc, cur) => acc * cur, 1);
};

const buildStrides = (shape: Shape): number[] => {
  const strides = new Array(shape.length);
  let accumulator = 1;
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    strides[axis] = accumulator;
    accumulator *= shape[axis];
  }
  return strides;
};

const flattenIndex = (coords: number[], strides: number[]): number => {
  let index = 0;
  for (let i = 0; i < coords.length; i++) {
    index += coords[i] * strides[i];
  }
  return index;
};

const broadcastShape = (a: Shape, b: Shape, op: string): Shape => {
  const rank = Math.max(a.length, b.length);
  const shape = new Array(rank);

  for (let i = 0; i < rank; i++) {
    const aDim = a[a.length - 1 - i] ?? 1;
    const bDim = b[b.length - 1 - i] ?? 1;
    if (aDim !== bDim && aDim !== 1 && bDim !== 1) {
      throw new Error(`${op} cannot broadcast shapes ${a} and ${b}`);
    }
    shape[rank - 1 - i] = Math.max(aDim, bDim);
  }

  return shape;
};

const unflattenIndex = (
  offset: number,
  shape: Shape,
  strides: number[]
): number[] => {
  let remainder = offset;
  const coords = new Array(shape.length);
  for (let axis = 0; axis < shape.length; axis++) {
    const stride = strides[axis];
    coords[axis] = Math.floor(remainder / stride);
    remainder %= stride;
  }
  return coords;
};

const broadcastIndex = (
  coords: number[],
  shape: Shape,
  strides: number[]
): number => {
  const offset = coords.length - shape.length;
  let index = 0;
  for (let axis = 0; axis < shape.length; axis++) {
    const dim = shape[axis];
    const coord = dim === 1 ? 0 : coords[axis + offset];
    index += coord * strides[axis];
  }
  return index;
};

const resolveTape = (
  a: Tensor,
  b?: Tensor
): Tape | undefined => {
  if (a.tape && b?.tape && a.tape !== b.tape) {
    throw new Error("Mixed tapes are not supported");
  }
  return a.tape ?? b?.tape;
};

const resolveTapeList = (tensors: Tensor[]): Tape | undefined => {
  let tape: Tape | undefined;
  for (const tensor of tensors) {
    if (!tensor.tape) continue;
    if (!tape) {
      tape = tensor.tape;
      continue;
    }
    if (tape !== tensor.tape) {
      throw new Error("Mixed tapes are not supported");
    }
  }
  return tape;
};

const normalizeAxis = (axis: number, rank: number): number => {
  const resolved = axis < 0 ? axis + rank : axis;
  if (resolved < 0 || resolved >= rank) {
    throw new Error(`Axis ${axis} is out of bounds for rank ${rank}`);
  }
  return resolved;
};

const normalizeAxes = (axis: number | number[], rank: number): number[] => {
  const axes = Array.isArray(axis) ? axis.slice() : [axis];
  const normalized = axes.map((ax) => normalizeAxis(ax, rank));
  const unique = Array.from(new Set(normalized));
  unique.sort((a, b) => a - b);
  return unique;
};

const isContiguous = (t: Tensor): boolean => {
  const expected = buildStrides(t.shape);
  for (let i = 0; i < expected.length; i++) {
    if (t.strides[i] !== expected[i]) return false;
  }
  return true;
};

export class Tensor {
  public readonly shape: Shape;
  readonly strides: number[];
  readonly size: number;
  readonly data: Float32Array;
  readonly grad: Float32Array;
  readonly requiresGrad: boolean;
  readonly tape?: Tape;

  constructor(
    shape: Shape,
    options?: {
      data?: Float32Array | number[];
      grad?: Float32Array;
      requiresGrad?: boolean;
      tape?: Tape;
      reuseData?: boolean;
      reuseGrad?: boolean;
    }
  ) {
    this.shape = [...shape];
    this.size = computeSize(this.shape);
    this.strides = buildStrides(this.shape);
    this.requiresGrad = options?.requiresGrad ?? false;
    this.tape = options?.tape;

    if (options?.data) {
      const payload = Array.isArray(options.data)
        ? new Float32Array(options.data)
        : options.data;
      if (payload.length !== this.size) {
        throw new Error(
          `Expected data length ${this.size}, received ${payload.length}`
        );
      }
      this.data = options.reuseData ? payload : new Float32Array(payload);
    } else {
      this.data = new Float32Array(this.size);
    }

    if (options?.grad) {
      if (options.grad.length !== this.size) {
        throw new Error(
          `Expected grad length ${this.size}, received ${options.grad.length}`
        );
      }
      this.grad = options.reuseGrad ? options.grad : new Float32Array(options.grad);
    } else {
      this.grad = new Float32Array(this.size);
    }
  }

  static zeros(
    shape: Shape,
    requiresGrad = false,
    tape?: Tape
  ): Tensor {
    return new Tensor(shape, { requiresGrad, tape });
  }

  static fromArray(
    shape: Shape,
    values: number[] | Float32Array,
    requiresGrad = false,
    tape?: Tape
  ): Tensor {
    return new Tensor(shape, {
      data: values,
      requiresGrad,
      tape
    });
  }

  static scalar(value: number, requiresGrad = false, tape?: Tape): Tensor {
    return new Tensor([], {
      data: new Float32Array([value]),
      requiresGrad,
      tape
    });
  }

  zeroGrad(): void {
    this.grad.fill(0);
  }

  backward(): void {
    if (!this.tape) {
      throw new Error("No tape attached to tensor for backprop");
    }
    if (this.size !== 1) {
      throw new Error("backward() requires a scalar tensor");
    }
    this.grad[0] = 1;
    this.tape.backward();
  }

  reshape(shape: Shape): Tensor {
    const nextSize = computeSize(shape);
    if (nextSize !== this.size) {
      throw new Error(
        `Cannot reshape size ${this.size} into shape ${shape}`
      );
    }
    return new Tensor(shape, {
      data: this.data,
      grad: this.grad,
      requiresGrad: this.requiresGrad,
      tape: this.tape,
      reuseData: true,
      reuseGrad: true
    });
  }

  view(shape: Shape): Tensor {
    return this.reshape(shape);
  }

  add(other: Tensor): Tensor {
    const outShape = broadcastShape(this.shape, other.shape, "add");
    const tape = resolveTape(this, other);
    const requiresGrad = this.requiresGrad || other.requiresGrad;
    const out = new Tensor(outShape, { requiresGrad, tape });

    const sameShape =
      this.shape.length === other.shape.length &&
      this.shape.every((dim, idx) => dim === other.shape[idx]);
    if (sameShape && isContiguous(this) && isContiguous(other)) {
      const aData = this.data;
      const bData = other.data;
      const outData = out.data;
      for (let i = 0; i < out.size; i++) {
        outData[i] = aData[i] + bData[i];
      }
      if (requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            if (this.requiresGrad) {
              const aGrad = this.grad;
              for (let i = 0; i < out.size; i++) {
                aGrad[i] += outGrad[i];
              }
            }
            if (other.requiresGrad) {
              const bGrad = other.grad;
              for (let i = 0; i < out.size; i++) {
                bGrad[i] += outGrad[i];
              }
            }
          }
        });
      }
      return out;
    }

    // Fast path for [B, ..., D] + [1, ..., D] (e.g. tokenEmb + posEmb)
    if (
      isContiguous(this) &&
      isContiguous(other) &&
      this.size === out.size &&
      other.size > 0 &&
      out.size % other.size === 0 &&
      this.shape.length === other.shape.length &&
      other.shape[0] === 1 &&
      this.shape.slice(1).every((dim, idx) => dim === other.shape[idx + 1])
    ) {
      const innerSize = other.size;
      const batches = out.size / innerSize;
      const aData = this.data;
      const bData = other.data;
      const outData = out.data;
      for (let b = 0; b < batches; b++) {
        const base = b * innerSize;
        for (let j = 0; j < innerSize; j++) {
          outData[base + j] = aData[base + j] + bData[j];
        }
      }
      if (requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            if (this.requiresGrad) {
              const aGrad = this.grad;
              for (let i = 0; i < out.size; i++) {
                aGrad[i] += outGrad[i];
              }
            }
            if (other.requiresGrad) {
              const bGrad = other.grad;
              for (let b = 0; b < batches; b++) {
                const base = b * innerSize;
                for (let j = 0; j < innerSize; j++) {
                  bGrad[j] += outGrad[base + j];
                }
              }
            }
          }
        });
      }
      return out;
    }

    const outStrides = out.strides;
    for (let i = 0; i < out.size; i++) {
      const coords = unflattenIndex(i, outShape, outStrides);
      const aIndex = broadcastIndex(coords, this.shape, this.strides);
      const bIndex = broadcastIndex(coords, other.shape, other.strides);
      out.data[i] = this.data[aIndex] + other.data[bIndex];
    }
    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const coords = unflattenIndex(i, outShape, outStrides);
            const aIndex = broadcastIndex(coords, this.shape, this.strides);
            const bIndex = broadcastIndex(coords, other.shape, other.strides);
            const grad = out.grad[i];
            if (this.requiresGrad) this.grad[aIndex] += grad;
            if (other.requiresGrad) other.grad[bIndex] += grad;
          }
        }
      });
    }
    return out;
  }

  addScalar(value: number): Tensor {
    const scalar = Tensor.scalar(value, false, this.tape);
    return this.add(scalar);
  }

  mul(other: Tensor): Tensor {
    const outShape = broadcastShape(this.shape, other.shape, "mul");
    const tape = resolveTape(this, other);
    const requiresGrad = this.requiresGrad || other.requiresGrad;
    const out = new Tensor(outShape, { requiresGrad, tape });

    const sameShape =
      this.shape.length === other.shape.length &&
      this.shape.every((dim, idx) => dim === other.shape[idx]);
    if (sameShape && isContiguous(this) && isContiguous(other)) {
      const aData = this.data;
      const bData = other.data;
      const outData = out.data;
      for (let i = 0; i < out.size; i++) {
        outData[i] = aData[i] * bData[i];
      }
      if (requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            if (this.requiresGrad) {
              const aGrad = this.grad;
              for (let i = 0; i < out.size; i++) {
                aGrad[i] += bData[i] * outGrad[i];
              }
            }
            if (other.requiresGrad) {
              const bGrad = other.grad;
              for (let i = 0; i < out.size; i++) {
                bGrad[i] += aData[i] * outGrad[i];
              }
            }
          }
        });
      }
      return out;
    }

    const outStrides = out.strides;
    for (let i = 0; i < out.size; i++) {
      const coords = unflattenIndex(i, outShape, outStrides);
      const aIndex = broadcastIndex(coords, this.shape, this.strides);
      const bIndex = broadcastIndex(coords, other.shape, other.strides);
      out.data[i] = this.data[aIndex] * other.data[bIndex];
    }
    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const coords = unflattenIndex(i, outShape, outStrides);
            const aIndex = broadcastIndex(coords, this.shape, this.strides);
            const bIndex = broadcastIndex(coords, other.shape, other.strides);
            const grad = out.grad[i];
            if (this.requiresGrad)
              this.grad[aIndex] += other.data[bIndex] * grad;
            if (other.requiresGrad)
              other.grad[bIndex] += this.data[aIndex] * grad;
          }
        }
      });
    }
    return out;
  }

  mulScalar(value: number): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    const inData = this.data;
    const outData = out.data;
    for (let i = 0; i < this.size; i++) {
      outData[i] = inData[i] * value;
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          const inGrad = this.grad;
          const outGrad = out.grad;
          for (let i = 0; i < out.size; i++) {
            inGrad[i] += outGrad[i] * value;
          }
        }
      });
    }
    return out;
  }

  divScalar(value: number): Tensor {
    const scalar = Tensor.scalar(value, false, this.tape);
    return this.div(scalar);
  }

  neg(): Tensor {
    return this.mulScalar(-1);
  }

  sub(other: Tensor): Tensor {
    return this.add(other.neg());
  }

  div(other: Tensor): Tensor {
    const tape = resolveTape(this, other);
    const requiresGrad = this.requiresGrad || other.requiresGrad;
    const outShape = broadcastShape(this.shape, other.shape, "div");
    const out = new Tensor(outShape, { requiresGrad, tape });
    const outStrides = out.strides;

    for (let i = 0; i < out.size; i++) {
      const coords = unflattenIndex(i, outShape, outStrides);
      const aIndex = broadcastIndex(coords, this.shape, this.strides);
      const bIndex = broadcastIndex(coords, other.shape, other.strides);
      out.data[i] = this.data[aIndex] / other.data[bIndex];
    }

    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const coords = unflattenIndex(i, outShape, outStrides);
            const aIndex = broadcastIndex(coords, this.shape, this.strides);
            const bIndex = broadcastIndex(coords, other.shape, other.strides);
            const grad = out.grad[i];
            const aVal = this.data[aIndex];
            const bVal = other.data[bIndex];
            if (this.requiresGrad) this.grad[aIndex] += grad / bVal;
            if (other.requiresGrad) other.grad[bIndex] -= (aVal / (bVal * bVal)) * grad;
          }
        }
      });
    }

    return out;
  }

  matmulBiasAct(
    other: Tensor,
    bias: Tensor,
    activation: "none" | "relu" | "tanh" | "gelu" = "none",
    dropoutP = 0
  ): Tensor {
    if (this.shape.length !== 2 || other.shape.length !== 2) {
      throw new Error("matmulBiasAct requires 2D tensors");
    }
    if (bias.shape.length !== 1) {
      throw new Error("matmulBiasAct requires 1D bias tensor");
    }
    const [m, k] = this.shape;
    const [kOther, n] = other.shape;
    if (k !== kOther || bias.shape[0] !== n) {
      throw new Error("matmulBiasAct requires matching dimensions");
    }

    const activationCode =
      activation === "relu" ? 1 : activation === "gelu" ? 2 : 0;
    const canUseWasm =
      useWasmLinear() &&
      activation !== "tanh" &&
      isContiguous(this) &&
      isContiguous(other) &&
      isContiguous(bias);

    if (canUseWasm) {
      const wasm = WasmMatmul.get();
      if (!wasm) {
        throw new Error("WASM linear requested but not initialized.");
      }
      const tape = resolveTapeList([this, other, bias]);
      const requiresGrad =
        this.requiresGrad || other.requiresGrad || bias.requiresGrad;
      const out = new Tensor([m, n], { requiresGrad, tape });
      const needPre =
        requiresGrad && Boolean(tape?.isEnabled()) && activationCode !== 0;
      const preData = needPre ? new Float32Array(m * n) : null;
      const dropoutSeed =
        dropoutP > 0 ? (((Math.random() * 0xffffffff) >>> 0) || 0x6d2b79f5) : 0;
      wasm.matmulBiasAct(
        this.data,
        other.data,
        bias.data,
        out.data,
        m,
        k,
        n,
        activationCode,
        preData,
        dropoutSeed,
        dropoutP
      );
      if (requiresGrad && tape) {
        tape.add({
          backward: () => {
            wasm.matmulBiasActBackward(
              this.data,
              other.data,
              bias.data,
              out.grad,
              this.grad,
              other.grad,
              bias.grad,
              m,
              k,
              n,
              activationCode,
              this.requiresGrad,
              other.requiresGrad,
              bias.requiresGrad,
              preData,
              dropoutSeed,
              dropoutP
            );
          }
        });
      }
      return out;
    }

    let out = this.matmul(other).add(bias);
    if (activation === "relu") {
      out = out.relu();
    } else if (activation === "tanh") {
      out = out.tanh();
    } else if (activation === "gelu") {
      out = out.gelu();
    }
    return out;
  }

  relu(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      const val = this.data[i];
      out.data[i] = val > 0 ? val : 0;
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            this.grad[i] += (this.data[i] > 0 ? 1 : 0) * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  sum(axis?: number | number[]): Tensor {
    const tape = resolveTape(this);
    if (axis === undefined) {
      const out = new Tensor([], {
        requiresGrad: this.requiresGrad,
        tape
      });
      let total = 0;
      for (let i = 0; i < this.size; i++) {
        total += this.data[i];
      }
      out.data[0] = total;
      if (this.requiresGrad && tape) {
        tape.add({
          backward: () => {
            const grad = out.grad[0];
            for (let i = 0; i < this.size; i++) {
              this.grad[i] += grad;
            }
          }
        });
      }
      return out;
    }

    if (this.shape.length === 0) {
      throw new Error("Cannot reduce scalar tensor by axis");
    }

    const axes = normalizeAxes(axis, this.shape.length);
    const axesSet = new Set(axes);
    const outShape = this.shape.filter((_, idx) => !axesSet.has(idx));
    const out = new Tensor(outShape, {
      requiresGrad: this.requiresGrad,
      tape
    });

    for (let i = 0; i < this.size; i++) {
      const coords = unflattenIndex(i, this.shape, this.strides);
      const outCoords = coords.filter((_, idx) => !axesSet.has(idx));
      const outIndex =
        outCoords.length === 0 ? 0 : flattenIndex(outCoords, out.strides);
      out.data[outIndex] += this.data[i];
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < this.size; i++) {
            const coords = unflattenIndex(i, this.shape, this.strides);
            const outCoords = coords.filter((_, idx) => !axesSet.has(idx));
            const outIndex =
              outCoords.length === 0 ? 0 : flattenIndex(outCoords, out.strides);
            this.grad[i] += out.grad[outIndex];
          }
        }
      });
    }

    return out;
  }

  mean(axis?: number | number[]): Tensor {
    if (axis === undefined) {
      return this.sum().mulScalar(1 / this.size);
    }
    const axes = normalizeAxes(axis, this.shape.length);
    const count = axes.reduce((acc, dim) => acc * this.shape[dim], 1);
    return this.sum(axes).mulScalar(1 / count);
  }

  max(axis?: number | number[]): Tensor {
    const tape = resolveTape(this);
    if (axis === undefined) {
      const out = new Tensor([], {
        requiresGrad: this.requiresGrad,
        tape
      });
      let maxVal = this.data[0];
      for (let i = 1; i < this.size; i++) {
        if (this.data[i] > maxVal) maxVal = this.data[i];
      }
      out.data[0] = maxVal;
      if (this.requiresGrad && tape) {
        tape.add({
          backward: () => {
            let count = 0;
            for (let i = 0; i < this.size; i++) {
              if (this.data[i] === maxVal) count += 1;
            }
            const share = count === 0 ? 0 : out.grad[0] / count;
            for (let i = 0; i < this.size; i++) {
              if (this.data[i] === maxVal) this.grad[i] += share;
            }
          }
        });
      }
      return out;
    }

    if (this.shape.length === 0) {
      throw new Error("Cannot reduce scalar tensor by axis");
    }

    const axes = normalizeAxes(axis, this.shape.length);
    const axesSet = new Set(axes);
    const outShape = this.shape.filter((_, idx) => !axesSet.has(idx));
    const out = new Tensor(outShape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < out.size; i++) {
      out.data[i] = -Infinity;
    }

    for (let i = 0; i < this.size; i++) {
      const coords = unflattenIndex(i, this.shape, this.strides);
      const outCoords = coords.filter((_, idx) => !axesSet.has(idx));
      const outIndex =
        outCoords.length === 0 ? 0 : flattenIndex(outCoords, out.strides);
      if (this.data[i] > out.data[outIndex]) {
        out.data[outIndex] = this.data[i];
      }
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          const counts = new Array(out.size).fill(0);
          for (let i = 0; i < this.size; i++) {
            const coords = unflattenIndex(i, this.shape, this.strides);
            const outCoords = coords.filter((_, idx) => !axesSet.has(idx));
            const outIndex =
              outCoords.length === 0 ? 0 : flattenIndex(outCoords, out.strides);
            if (this.data[i] === out.data[outIndex]) {
              counts[outIndex] += 1;
            }
          }

          for (let i = 0; i < this.size; i++) {
            const coords = unflattenIndex(i, this.shape, this.strides);
            const outCoords = coords.filter((_, idx) => !axesSet.has(idx));
            const outIndex =
              outCoords.length === 0 ? 0 : flattenIndex(outCoords, out.strides);
            if (this.data[i] === out.data[outIndex]) {
              const share =
                counts[outIndex] === 0 ? 0 : out.grad[outIndex] / counts[outIndex];
              this.grad[i] += share;
            }
          }
        }
      });
    }

    return out;
  }

  layerNorm(gamma?: Tensor, beta?: Tensor, eps = 1e-5): Tensor {
    if (this.shape.length === 0) {
      throw new Error("layerNorm requires at least one dimension");
    }

    const featureDim = this.shape[this.shape.length - 1];
    if (gamma && (gamma.shape.length !== 1 || gamma.shape[0] !== featureDim)) {
      throw new Error("layerNorm gamma must match feature dimension");
    }
    if (beta && (beta.shape.length !== 1 || beta.shape[0] !== featureDim)) {
      throw new Error("layerNorm beta must match feature dimension");
    }

    const expectedStrides = buildStrides(this.shape);
    const isContiguous = this.strides.every(
      (stride, idx) => stride === expectedStrides[idx]
    );
    if (isContiguous) {
      const tensors: Tensor[] = [this];
      if (gamma) tensors.push(gamma);
      if (beta) tensors.push(beta);
      const tape = resolveTapeList(tensors);
      const requiresGrad =
        this.requiresGrad ||
        (gamma?.requiresGrad ?? false) ||
        (beta?.requiresGrad ?? false);
      const out = new Tensor(this.shape, { requiresGrad, tape });
      const rows = this.size / featureDim;
      const inData = this.data;
      const outData = out.data;
      const gammaData = gamma?.data ?? null;
      const betaData = beta?.data ?? null;
      if (useWasmLayerNorm()) {
        const wasm = WasmMatmul.get();
        if (!wasm) {
          throw new Error("WASM layerNorm requested but not initialized.");
        }
        wasm.layerNorm(
          inData,
          gammaData,
          betaData,
          outData,
          rows,
          featureDim,
          eps
        );
        if (requiresGrad && tape) {
          tape.add({
            backward: () => {
              wasm.layerNormBackward(
                inData,
                gammaData,
                out.grad,
                this.grad,
                gamma?.grad ?? null,
                beta?.grad ?? null,
                rows,
                featureDim,
                eps,
                this.requiresGrad,
                gamma?.requiresGrad ?? false,
                beta?.requiresGrad ?? false
              );
            }
          });
        }
        return out;
      }
      const means = new Float32Array(rows);
      const invStds = new Float32Array(rows);

      for (let row = 0; row < rows; row++) {
        const offset = row * featureDim;
        let mean = 0;
        for (let j = 0; j < featureDim; j++) {
          mean += inData[offset + j];
        }
        mean /= featureDim;
        let variance = 0;
        for (let j = 0; j < featureDim; j++) {
          const diff = inData[offset + j] - mean;
          variance += diff * diff;
        }
        variance /= featureDim;
        const invStd = 1 / Math.sqrt(variance + eps);
        means[row] = mean;
        invStds[row] = invStd;

        for (let j = 0; j < featureDim; j++) {
          const y = (inData[offset + j] - mean) * invStd;
          let val = y;
          if (gammaData) val *= gammaData[j];
          if (betaData) val += betaData[j];
          outData[offset + j] = val;
        }
      }

      if (requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            const inGrad = this.grad;
            const gammaGrad = gamma?.grad ?? null;
            const betaGrad = beta?.grad ?? null;
            for (let row = 0; row < rows; row++) {
              const offset = row * featureDim;
              const mean = means[row];
              const invStd = invStds[row];
              let sumDy = 0;
              let sumDyY = 0;
              for (let j = 0; j < featureDim; j++) {
                const dy = outGrad[offset + j];
                const y = (inData[offset + j] - mean) * invStd;
                const dyGamma = gammaData ? dy * gammaData[j] : dy;
                sumDy += dyGamma;
                sumDyY += dyGamma * y;
                if (gammaGrad && gamma?.requiresGrad) {
                  gammaGrad[j] += dy * y;
                }
                if (betaGrad && beta?.requiresGrad) {
                  betaGrad[j] += dy;
                }
              }
              if (this.requiresGrad) {
                const scale = invStd / featureDim;
                for (let j = 0; j < featureDim; j++) {
                  const dy = outGrad[offset + j];
                  const y = (inData[offset + j] - mean) * invStd;
                  const dyGamma = gammaData ? dy * gammaData[j] : dy;
                  inGrad[offset + j] +=
                    scale * (featureDim * dyGamma - sumDy - y * sumDyY);
                }
              }
            }
          }
        });
      }
      return out;
    }

    const mean = this.mean(this.shape.length - 1);
    const meanExpanded = mean.view([...mean.shape, 1]);
    const centered = this.sub(meanExpanded);
    const variance = centered.mul(centered).mean(this.shape.length - 1);
    const varianceExpanded = variance.view([...variance.shape, 1]);
    const norm = centered.div(varianceExpanded.addScalar(eps).sqrt());
    let out = norm;
    if (gamma) {
      out = out.mul(gamma);
    }
    if (beta) {
      out = out.add(beta);
    }
    return out;
  }

  exp(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      out.data[i] = Math.exp(this.data[i]);
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            this.grad[i] += out.data[i] * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  log(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      out.data[i] = Math.log(this.data[i]);
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            this.grad[i] += (1 / this.data[i]) * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  tanh(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      out.data[i] = Math.tanh(this.data[i]);
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const t = out.data[i];
            this.grad[i] += (1 - t * t) * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  // https://arxiv.org/pdf/1606.08415v3
  gelu(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    const a = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < this.size; i++) {
      const x = this.data[i];
      const x3 = x * x * x;
      const inner = a * (x + 0.044715 * x3);
      out.data[i] = 0.5 * x * (1 + Math.tanh(inner));
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          const aLocal = Math.sqrt(2 / Math.PI);
          for (let i = 0; i < out.size; i++) {
            const x = this.data[i];
            const x2 = x * x;
            const x3 = x2 * x;
            const inner = aLocal * (x + 0.044715 * x3);
            const t = Math.tanh(inner);
            const sech2 = 1 - t * t;
            const innerGrad = aLocal * (1 + 3 * 0.044715 * x2);
            const grad = 0.5 * (1 + t) + 0.5 * x * sech2 * innerGrad;
            this.grad[i] += grad * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  sigmoid(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      const val = this.data[i];
      out.data[i] = 1 / (1 + Math.exp(-val));
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const s = out.data[i];
            this.grad[i] += s * (1 - s) * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  sqrt(): Tensor {
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    for (let i = 0; i < this.size; i++) {
      out.data[i] = Math.sqrt(this.data[i]);
    }
    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const denom = out.data[i] === 0 ? 0 : 0.5 / out.data[i];
            this.grad[i] += denom * out.grad[i];
          }
        }
      });
    }
    return out;
  }

  softmax(dim?: number): Tensor {
    if (this.shape.length === 0) {
      throw new Error("softmax requires at least one dimension");
    }
    const axis = normalizeAxis(
      dim ?? this.shape.length - 1,
      this.shape.length
    );
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    const axisSize = this.shape[axis];
    const isLastAxis = axis === this.shape.length - 1;
    const expectedStrides = buildStrides(this.shape);
    const isContiguous = this.strides.every(
      (stride, idx) => stride === expectedStrides[idx]
    );
    if (isLastAxis && isContiguous) {
      const rows = this.size / axisSize;
      const inData = this.data;
      const outData = out.data;
      for (let row = 0; row < rows; row++) {
        const offset = row * axisSize;
        let maxVal = -Infinity;
        for (let j = 0; j < axisSize; j++) {
          const val = inData[offset + j];
          if (val > maxVal) maxVal = val;
        }
        let sumExp = 0;
        for (let j = 0; j < axisSize; j++) {
          const expVal = Math.exp(inData[offset + j] - maxVal);
          outData[offset + j] = expVal;
          sumExp += expVal;
        }
        for (let j = 0; j < axisSize; j++) {
          outData[offset + j] /= sumExp;
        }
      }

      if (this.requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            const inGrad = this.grad;
            for (let row = 0; row < rows; row++) {
              const offset = row * axisSize;
              let dot = 0;
              for (let j = 0; j < axisSize; j++) {
                dot += outGrad[offset + j] * outData[offset + j];
              }
              for (let j = 0; j < axisSize; j++) {
                inGrad[offset + j] +=
                  outData[offset + j] * (outGrad[offset + j] - dot);
              }
            }
          }
        });
      }
      return out;
    }

    const baseShape = this.shape.filter((_, idx) => idx !== axis);
    const baseStrides = buildStrides(baseShape);
    const baseSize = computeSize(baseShape);

    for (let baseIndex = 0; baseIndex < baseSize; baseIndex++) {
      const baseCoords = unflattenIndex(baseIndex, baseShape, baseStrides);
      let maxVal = -Infinity;
      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const index = flattenIndex(coords, this.strides);
        const val = this.data[index];
        if (val > maxVal) maxVal = val;
      }

      let sumExp = 0;
      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const srcIndex = flattenIndex(coords, this.strides);
        const outIndex = flattenIndex(coords, out.strides);
        const expVal = Math.exp(this.data[srcIndex] - maxVal);
        out.data[outIndex] = expVal;
        sumExp += expVal;
      }

      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const outIndex = flattenIndex(coords, out.strides);
        out.data[outIndex] /= sumExp;
      }
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let baseIndex = 0; baseIndex < baseSize; baseIndex++) {
            const baseCoords = unflattenIndex(baseIndex, baseShape, baseStrides);
            let dot = 0;
            for (let axisVal = 0; axisVal < axisSize; axisVal++) {
              const coords = new Array(this.shape.length);
              let cursor = 0;
              for (let idx = 0; idx < this.shape.length; idx++) {
                if (idx === axis) {
                  coords[idx] = axisVal;
                } else {
                  coords[idx] = baseCoords[cursor++];
                }
              }
              const outIndex = flattenIndex(coords, out.strides);
              dot += out.grad[outIndex] * out.data[outIndex];
            }
            for (let axisVal = 0; axisVal < axisSize; axisVal++) {
              const coords = new Array(this.shape.length);
              let cursor = 0;
              for (let idx = 0; idx < this.shape.length; idx++) {
                if (idx === axis) {
                  coords[idx] = axisVal;
                } else {
                  coords[idx] = baseCoords[cursor++];
                }
              }
              const srcIndex = flattenIndex(coords, this.strides);
              const outIndex = flattenIndex(coords, out.strides);
              this.grad[srcIndex] +=
                out.data[outIndex] * (out.grad[outIndex] - dot);
            }
          }
        }
      });
    }

    return out;
  }

  logsoftmax(dim?: number): Tensor {
    if (this.shape.length === 0) {
      throw new Error("logsoftmax requires at least one dimension");
    }
    const axis = normalizeAxis(
      dim ?? this.shape.length - 1,
      this.shape.length
    );
    const tape = resolveTape(this);
    const out = new Tensor(this.shape, {
      requiresGrad: this.requiresGrad,
      tape
    });
    const axisSize = this.shape[axis];
    const isLastAxis = axis === this.shape.length - 1;
    const expectedStrides = buildStrides(this.shape);
    const isContiguous = this.strides.every(
      (stride, idx) => stride === expectedStrides[idx]
    );
    if (isLastAxis && isContiguous) {
      const rows = this.size / axisSize;
      const inData = this.data;
      const outData = out.data;
      for (let row = 0; row < rows; row++) {
        const offset = row * axisSize;
        let maxVal = -Infinity;
        for (let j = 0; j < axisSize; j++) {
          const val = inData[offset + j];
          if (val > maxVal) maxVal = val;
        }
        let sumExp = 0;
        for (let j = 0; j < axisSize; j++) {
          sumExp += Math.exp(inData[offset + j] - maxVal);
        }
        const logSumExp = Math.log(sumExp) + maxVal;
        for (let j = 0; j < axisSize; j++) {
          outData[offset + j] = inData[offset + j] - logSumExp;
        }
      }

      if (this.requiresGrad && tape) {
        tape.add({
          backward: () => {
            const outGrad = out.grad;
            const inGrad = this.grad;
            for (let row = 0; row < rows; row++) {
              const offset = row * axisSize;
              let sumGrad = 0;
              for (let j = 0; j < axisSize; j++) {
                sumGrad += outGrad[offset + j];
              }
              for (let j = 0; j < axisSize; j++) {
                const softmaxVal = Math.exp(outData[offset + j]);
                inGrad[offset + j] += outGrad[offset + j] - softmaxVal * sumGrad;
              }
            }
          }
        });
      }
      return out;
    }

    const baseShape = this.shape.filter((_, idx) => idx !== axis);
    const baseStrides = buildStrides(baseShape);
    const baseSize = computeSize(baseShape);

    for (let baseIndex = 0; baseIndex < baseSize; baseIndex++) {
      const baseCoords = unflattenIndex(baseIndex, baseShape, baseStrides);
      let maxVal = -Infinity;
      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const index = flattenIndex(coords, this.strides);
        const val = this.data[index];
        if (val > maxVal) maxVal = val;
      }

      let sumExp = 0;
      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const index = flattenIndex(coords, this.strides);
        sumExp += Math.exp(this.data[index] - maxVal);
      }
      const logSumExp = Math.log(sumExp) + maxVal;
      for (let axisVal = 0; axisVal < axisSize; axisVal++) {
        const coords = new Array(this.shape.length);
        let cursor = 0;
        for (let idx = 0; idx < this.shape.length; idx++) {
          if (idx === axis) {
            coords[idx] = axisVal;
          } else {
            coords[idx] = baseCoords[cursor++];
          }
        }
        const srcIndex = flattenIndex(coords, this.strides);
        const outIndex = flattenIndex(coords, out.strides);
        out.data[outIndex] = this.data[srcIndex] - logSumExp;
      }
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let baseIndex = 0; baseIndex < baseSize; baseIndex++) {
            const baseCoords = unflattenIndex(baseIndex, baseShape, baseStrides);
            let sumGrad = 0;
            for (let axisVal = 0; axisVal < axisSize; axisVal++) {
              const coords = new Array(this.shape.length);
              let cursor = 0;
              for (let idx = 0; idx < this.shape.length; idx++) {
                if (idx === axis) {
                  coords[idx] = axisVal;
                } else {
                  coords[idx] = baseCoords[cursor++];
                }
              }
              const outIndex = flattenIndex(coords, out.strides);
              sumGrad += out.grad[outIndex];
            }
            for (let axisVal = 0; axisVal < axisSize; axisVal++) {
              const coords = new Array(this.shape.length);
              let cursor = 0;
              for (let idx = 0; idx < this.shape.length; idx++) {
                if (idx === axis) {
                  coords[idx] = axisVal;
                } else {
                  coords[idx] = baseCoords[cursor++];
                }
              }
              const srcIndex = flattenIndex(coords, this.strides);
              const outIndex = flattenIndex(coords, out.strides);
              const softmaxVal = Math.exp(out.data[outIndex]);
              this.grad[srcIndex] += out.grad[outIndex] - softmaxVal * sumGrad;
            }
          }
        }
      });
    }

    return out;
  }

  matmul(other: Tensor): Tensor {
    const startNs = MATMUL_PROFILE ? process.hrtime.bigint() : 0n;
    if (this.shape.length < 2 || other.shape.length < 2) {
      throw new Error("matmul requires tensors with at least 2 dimensions");
    }
    const batchShape = this.shape.slice(0, -2);
    const otherBatchShape = other.shape.slice(0, -2);
    if (batchShape.length !== otherBatchShape.length) {
      throw new Error("matmul requires matching batch ranks");
    }
    for (let i = 0; i < batchShape.length; i++) {
      if (batchShape[i] !== otherBatchShape[i]) {
        throw new Error("matmul requires matching batch dimensions");
      }
    }

    const m = this.shape[this.shape.length - 2];
    const k = this.shape[this.shape.length - 1];
    const kOther = other.shape[other.shape.length - 2];
    const n = other.shape[other.shape.length - 1];
    if (k !== kOther) {
      throw new Error("matmul requires inner dimensions to match");
    }

    const tape = resolveTape(this, other);
    const requiresGrad = this.requiresGrad || other.requiresGrad;
    const outShape = [...batchShape, m, n];
    const out = new Tensor(outShape, { requiresGrad, tape });
    const batchSize = batchShape.length
      ? batchShape.reduce((acc, cur) => acc * cur, 1)
      : 1;
    const batchStrides = batchShape.length ? buildStrides(batchShape) : [];
    const aData = this.data;
    const bData = other.data;
    const outData = out.data;
    const aStrideM = this.strides[this.strides.length - 2];
    const aStrideK = this.strides[this.strides.length - 1];
    const bStrideK = other.strides[other.strides.length - 2];
    const bStrideN = other.strides[other.strides.length - 1];
    const outStrideM = out.strides[out.strides.length - 2];
    const outStrideN = out.strides[out.strides.length - 1];

    const canUseWasm =
      useWasmMatmul() &&
      batchShape.length === 0 &&
      isContiguous(this) &&
      isContiguous(other) &&
      isContiguous(out);

    if (canUseWasm) {
      const wasm = WasmMatmul.get();
      if (wasm) {
        wasm.matmul(this.data, other.data, out.data, m, k, n);
      } else {
        throw new Error("WASM matmul requested but not initialized.");
      }
    } else {
      for (let batchIndex = 0; batchIndex < batchSize; batchIndex++) {
      const batchCoords =
        batchShape.length === 0
          ? []
          : unflattenIndex(batchIndex, batchShape, batchStrides);
      const baseA = batchCoords.length
        ? flattenIndex(batchCoords, this.strides)
        : 0;
      const baseB = batchCoords.length
        ? flattenIndex(batchCoords, other.strides)
        : 0;
      const baseOut = batchCoords.length
        ? flattenIndex(batchCoords, out.strides)
        : 0;

      for (let i = 0; i < m; i++) {
        const aRowBase = baseA + i * aStrideM;
        const outRowBase = baseOut + i * outStrideM;
        for (let p = 0; p < k; p++) {
          const aVal = aData[aRowBase + p * aStrideK];
          const bRowBase = baseB + p * bStrideK;
          for (let j = 0; j < n; j++) {
            const outIndex = outRowBase + j * outStrideN;
            outData[outIndex] += aVal * bData[bRowBase + j * bStrideN];
          }
        }
      }
      }
    }

    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          const batchSize = batchShape.length
            ? batchShape.reduce((acc, cur) => acc * cur, 1)
            : 1;
          const batchStrides = batchShape.length ? buildStrides(batchShape) : [];
          const aData = this.data;
          const aGrad = this.grad;
          const bData = other.data;
          const bGrad = other.grad;
          const outGrad = out.grad;
          const aStrideM = this.strides[this.strides.length - 2];
          const aStrideK = this.strides[this.strides.length - 1];
          const bStrideK = other.strides[other.strides.length - 2];
          const bStrideN = other.strides[other.strides.length - 1];
          const outStrideM = out.strides[out.strides.length - 2];
          const outStrideN = out.strides[out.strides.length - 1];

          if (canUseWasm && batchShape.length === 0) {
            const wasm = WasmMatmul.get();
            if (!wasm) {
              throw new Error("WASM matmul requested but not initialized.");
            }
            wasm.matmulBackward(
              this.data,
              other.data,
              out.grad,
              this.grad,
              other.grad,
              m,
              k,
              n,
              this.requiresGrad,
              other.requiresGrad
            );
            return;
          }

          for (let batchIndex = 0; batchIndex < batchSize; batchIndex++) {
            const batchCoords =
              batchShape.length === 0
                ? []
                : unflattenIndex(batchIndex, batchShape, batchStrides);
            const baseA = batchCoords.length
              ? flattenIndex(batchCoords, this.strides)
              : 0;
            const baseB = batchCoords.length
              ? flattenIndex(batchCoords, other.strides)
              : 0;
            const baseOut = batchCoords.length
              ? flattenIndex(batchCoords, out.strides)
              : 0;

            if (this.requiresGrad) {
              for (let i = 0; i < m; i++) {
                const aRowBase = baseA + i * aStrideM;
                const outRowBase = baseOut + i * outStrideM;
                for (let p = 0; p < k; p++) {
                  const bRowBase = baseB + p * bStrideK;
                  let acc = 0;
                  for (let j = 0; j < n; j++) {
                    acc +=
                      outGrad[outRowBase + j * outStrideN] *
                      bData[bRowBase + j * bStrideN];
                  }
                  aGrad[aRowBase + p * aStrideK] += acc;
                }
              }
            }

            if (other.requiresGrad) {
              for (let p = 0; p < k; p++) {
                const bRowBase = baseB + p * bStrideK;
                for (let i = 0; i < m; i++) {
                  const aVal = aData[baseA + i * aStrideM + p * aStrideK];
                  const outRowBase = baseOut + i * outStrideM;
                  for (let j = 0; j < n; j++) {
                    bGrad[bRowBase + j * bStrideN] +=
                      aVal * outGrad[outRowBase + j * outStrideN];
                  }
                }
              }
            }
          }
        }
      });
    }

    if (MATMUL_PROFILE) {
      const elapsedMs = Number(process.hrtime.bigint() - startNs) / 1e6;
      matmulCalls += 1;
      matmulTimeMs += elapsedMs;
      if (matmulCalls >= MATMUL_LOG_EVERY) {
        const avgMs = matmulTimeMs / matmulCalls;
        console.log(
          `[profile] matmul calls=${matmulCalls} total_ms=${matmulTimeMs.toFixed(1)} avg_ms=${avgMs.toFixed(3)}`
        );
        matmulCalls = 0;
        matmulTimeMs = 0;
      }
    }

    return out;
  }

  slice(dim: number, start?: number, end?: number, step = 1): Tensor {
    const axis = normalizeAxis(dim, this.shape.length);
    const length = this.shape[axis];

    const resolvedStep = step ?? 1;
    if (resolvedStep <= 0) {
      throw new Error("slice step must be positive");
    }

    const rawStart = start ?? 0;
    const rawEnd = end ?? length;

    const clamp = (value: number) => Math.min(Math.max(value, 0), length);
    const normalize = (value: number) =>
      value < 0 ? clamp(length + value) : clamp(value);

    const normalizedStart = normalize(rawStart);
    const normalizedEnd = normalize(rawEnd);

    const indices: number[] = [];
    for (let i = normalizedStart; i < normalizedEnd; i += resolvedStep) {
      indices.push(i);
    }

    const outShape = [...this.shape];
    outShape[axis] = indices.length;
    const tape = resolveTape(this);
    const out = new Tensor(outShape, {
      requiresGrad: this.requiresGrad,
      tape
    });

    for (let i = 0; i < out.size; i++) {
      const coords = unflattenIndex(i, outShape, out.strides);
      const srcCoords = coords.slice();
      srcCoords[axis] = indices[coords[axis]];
      const srcIndex = flattenIndex(srcCoords, this.strides);
      out.data[i] = this.data[srcIndex];
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const coords = unflattenIndex(i, outShape, out.strides);
            const srcCoords = coords.slice();
            srcCoords[axis] = indices[coords[axis]];
            const srcIndex = flattenIndex(srcCoords, this.strides);
            this.grad[srcIndex] += out.grad[i];
          }
        }
      });
    }

    return out;
  }

  gather(dim: number, indices: Tensor): Tensor {
    const axis = normalizeAxis(dim, this.shape.length);
    const axisLength = this.shape[axis];
    const beforeDims = this.shape.slice(0, axis);
    const afterDims = this.shape.slice(axis + 1);
    const resultShape = [...beforeDims, ...indices.shape, ...afterDims];
    const tape = resolveTape(this);
    const out = new Tensor(resultShape, {
      requiresGrad: this.requiresGrad,
      tape
    });

    const srcCoords = new Array(this.shape.length).fill(0);
    const dstCoords = new Array(resultShape.length).fill(0);
    const indexCoords = new Array(indices.shape.length).fill(0);

    const normalizeIndex = (value: number): number => {
      if (!Number.isFinite(value)) {
        throw new Error("Index tensor contains non-finite values");
      }
      if (!Number.isInteger(value)) {
        throw new Error("Index tensor must contain integer values");
      }

      let normalized = value;
      if (normalized < 0) {
        normalized = axisLength + normalized;
      }
      if (normalized < 0 || normalized >= axisLength) {
        throw new Error(
          `Index ${value} is out of bounds for axis length ${axisLength}`
        );
      }
      return normalized;
    };

    // Fast path for embedding table lookup: 2D contiguous tensor gathered on axis 0
    if (
      axis === 0 &&
      this.shape.length === 2 &&
      isContiguous(this) &&
      isContiguous(indices)
    ) {
      const embedDim = this.shape[1];
      const numIndices = indices.size;
      const resolvedIndices = new Int32Array(numIndices);
      const srcData = this.data;
      const outData = out.data;
      for (let i = 0; i < numIndices; i++) {
        const row = normalizeIndex(indices.data[i]);
        resolvedIndices[i] = row;
        const srcBase = row * embedDim;
        const dstBase = i * embedDim;
        for (let d = 0; d < embedDim; d++) {
          outData[dstBase + d] = srcData[srcBase + d];
        }
      }
      if (this.requiresGrad && tape) {
        tape.add({
          backward: () => {
            const srcGrad = this.grad;
            const outGrad = out.grad;
            for (let i = 0; i < numIndices; i++) {
              const srcBase = resolvedIndices[i] * embedDim;
              const dstBase = i * embedDim;
              for (let d = 0; d < embedDim; d++) {
                srcGrad[srcBase + d] += outGrad[dstBase + d];
              }
            }
          }
        });
      }
      return out;
    }

    const writeValue = (srcIndex: number, dstIndex: number) => {
      out.data[dstIndex] = this.data[srcIndex];
    };

    const fillAfter = (depth: number) => {
      if (depth === afterDims.length) {
        const srcIndex = flattenIndex(srcCoords, this.strides);
        const dstIndex = flattenIndex(dstCoords, out.strides);
        writeValue(srcIndex, dstIndex);
        return;
      }

      const srcAxis = axis + 1 + depth;
      const dstAxis = beforeDims.length + indices.shape.length + depth;
      for (let i = 0; i < afterDims[depth]; i++) {
        srcCoords[srcAxis] = i;
        dstCoords[dstAxis] = i;
        fillAfter(depth + 1);
      }
    };

    const fillIndices = (depth: number) => {
      if (depth === indices.shape.length) {
        const indexValue = normalizeIndex(
          indices.data[flattenIndex(indexCoords, indices.strides)]
        );
        srcCoords[axis] = indexValue;
        fillAfter(0);
        return;
      }

      const dstAxis = beforeDims.length + depth;
      for (let i = 0; i < indices.shape[depth]; i++) {
        indexCoords[depth] = i;
        dstCoords[dstAxis] = i;
        fillIndices(depth + 1);
      }
    };

    const fillBefore = (depth: number) => {
      if (depth === beforeDims.length) {
        fillIndices(0);
        return;
      }

      for (let i = 0; i < beforeDims[depth]; i++) {
        srcCoords[depth] = i;
        dstCoords[depth] = i;
        fillBefore(depth + 1);
      }
    };

    fillBefore(0);

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          const addGrad = (srcIndex: number, dstIndex: number) => {
            this.grad[srcIndex] += out.grad[dstIndex];
          };

          const fillAfterGrad = (depth: number) => {
            if (depth === afterDims.length) {
              const srcIndex = flattenIndex(srcCoords, this.strides);
              const dstIndex = flattenIndex(dstCoords, out.strides);
              addGrad(srcIndex, dstIndex);
              return;
            }

            const srcAxis = axis + 1 + depth;
            const dstAxis = beforeDims.length + indices.shape.length + depth;
            for (let i = 0; i < afterDims[depth]; i++) {
              srcCoords[srcAxis] = i;
              dstCoords[dstAxis] = i;
              fillAfterGrad(depth + 1);
            }
          };

          const fillIndicesGrad = (depth: number) => {
            if (depth === indices.shape.length) {
              const indexValue = normalizeIndex(
                indices.data[flattenIndex(indexCoords, indices.strides)]
              );
              srcCoords[axis] = indexValue;
              fillAfterGrad(0);
              return;
            }

            const dstAxis = beforeDims.length + depth;
            for (let i = 0; i < indices.shape[depth]; i++) {
              indexCoords[depth] = i;
              dstCoords[dstAxis] = i;
              fillIndicesGrad(depth + 1);
            }
          };

          const fillBeforeGrad = (depth: number) => {
            if (depth === beforeDims.length) {
              fillIndicesGrad(0);
              return;
            }

            for (let i = 0; i < beforeDims[depth]; i++) {
              srcCoords[depth] = i;
              dstCoords[depth] = i;
              fillBeforeGrad(depth + 1);
            }
          };

          fillBeforeGrad(0);
        }
      });
    }

    return out;
  }

  permute(order: number[]): Tensor {
    if (order.length !== this.shape.length) {
      throw new Error("permute requires a full axis order");
    }
    const seen = new Set(order);
    if (seen.size !== order.length) {
      throw new Error("permute order must be a permutation");
    }
    for (const axis of order) {
      if (axis < 0 || axis >= this.shape.length) {
        throw new Error("permute axis out of bounds");
      }
    }

    const nextShape = order.map((axis) => this.shape[axis]);
    const tape = resolveTape(this);
    const out = new Tensor(nextShape, {
      requiresGrad: this.requiresGrad,
      tape
    });

    for (let i = 0; i < out.size; i++) {
      const outCoords = unflattenIndex(i, nextShape, out.strides);
      const srcCoords = new Array(this.shape.length);
      for (let axis = 0; axis < order.length; axis++) {
        srcCoords[order[axis]] = outCoords[axis];
      }
      const srcIndex = flattenIndex(srcCoords, this.strides);
      out.data[i] = this.data[srcIndex];
    }

    if (this.requiresGrad && tape) {
      tape.add({
        backward: () => {
          for (let i = 0; i < out.size; i++) {
            const outCoords = unflattenIndex(i, nextShape, out.strides);
            const srcCoords = new Array(this.shape.length);
            for (let axis = 0; axis < order.length; axis++) {
              srcCoords[order[axis]] = outCoords[axis];
            }
            const srcIndex = flattenIndex(srcCoords, this.strides);
            this.grad[srcIndex] += out.grad[i];
          }
        }
      });
    }

    return out;
  }

  transpose(dim0 = 0, dim1 = 1): Tensor {
    if (this.shape.length < 2) {
      throw new Error("transpose requires at least two dimensions");
    }
    const axis0 = normalizeAxis(dim0, this.shape.length);
    const axis1 = normalizeAxis(dim1, this.shape.length);
    const order = this.shape.map((_, idx) => idx);
    const tmp = order[axis0];
    order[axis0] = order[axis1];
    order[axis1] = tmp;
    return this.permute(order);
  }

  static concat(dim: number, tensors: Tensor[]): Tensor {
    if (tensors.length === 0) {
      throw new Error("concat requires at least one tensor");
    }
    const ref = tensors[0];
    const axis = normalizeAxis(dim, ref.shape.length);
    const tape = resolveTapeList(tensors);
    const requiresGrad = tensors.some((t) => t.requiresGrad);

    tensors.forEach((tensor) => {
      if (tensor.shape.length !== ref.shape.length) {
        throw new Error("concat requires matching ranks");
      }
      tensor.shape.forEach((size, idx) => {
        if (idx !== axis && size !== ref.shape[idx]) {
          throw new Error("concat requires matching shapes");
        }
      });
    });

    const outShape = [...ref.shape];
    outShape[axis] = tensors.reduce((acc, t) => acc + t.shape[axis], 0);
    const out = new Tensor(outShape, { requiresGrad, tape });

    let offset = 0;
    for (const tensor of tensors) {
      for (let i = 0; i < tensor.size; i++) {
        const coords = unflattenIndex(i, tensor.shape, tensor.strides);
        const dstCoords = coords.slice();
        dstCoords[axis] += offset;
        const dstIndex = flattenIndex(dstCoords, out.strides);
        out.data[dstIndex] = tensor.data[i];
      }
      offset += tensor.shape[axis];
    }

    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          let gradOffset = 0;
          for (const tensor of tensors) {
            if (!tensor.requiresGrad) {
              gradOffset += tensor.shape[axis];
              continue;
            }
            for (let i = 0; i < tensor.size; i++) {
              const coords = unflattenIndex(i, tensor.shape, tensor.strides);
              const dstCoords = coords.slice();
              dstCoords[axis] += gradOffset;
              const dstIndex = flattenIndex(dstCoords, out.strides);
              tensor.grad[i] += out.grad[dstIndex];
            }
            gradOffset += tensor.shape[axis];
          }
        }
      });
    }

    return out;
  }

  static stack(dim: number, tensors: Tensor[]): Tensor {
    if (tensors.length === 0) {
      throw new Error("stack requires at least one tensor");
    }
    const ref = tensors[0];
    const rank = ref.shape.length;
    const axis = dim < 0 ? dim + rank + 1 : dim;
    if (axis < 0 || axis > rank) {
      throw new Error(`Axis ${dim} is out of bounds for rank ${rank + 1}`);
    }

    const tape = resolveTapeList(tensors);
    const requiresGrad = tensors.some((t) => t.requiresGrad);

    tensors.forEach((tensor) => {
      if (tensor.shape.length !== rank) {
        throw new Error("stack requires matching ranks");
      }
      tensor.shape.forEach((size, idx) => {
        if (size !== ref.shape[idx]) {
          throw new Error("stack requires matching shapes");
        }
      });
    });

    const outShape = [...ref.shape];
    outShape.splice(axis, 0, tensors.length);
    const out = new Tensor(outShape, { requiresGrad, tape });

    tensors.forEach((tensor, tensorIndex) => {
      for (let i = 0; i < tensor.size; i++) {
        const coords = unflattenIndex(i, tensor.shape, tensor.strides);
        const dstCoords = new Array(rank + 1);
        let cursor = 0;
        for (let axisIdx = 0; axisIdx < rank + 1; axisIdx++) {
          if (axisIdx === axis) {
            dstCoords[axisIdx] = tensorIndex;
          } else {
            dstCoords[axisIdx] = coords[cursor++];
          }
        }
        const dstIndex = flattenIndex(dstCoords, out.strides);
        out.data[dstIndex] = tensor.data[i];
      }
    });

    if (requiresGrad && tape) {
      tape.add({
        backward: () => {
          tensors.forEach((tensor, tensorIndex) => {
            if (!tensor.requiresGrad) return;
            for (let i = 0; i < tensor.size; i++) {
              const coords = unflattenIndex(i, tensor.shape, tensor.strides);
              const dstCoords = new Array(rank + 1);
              let cursor = 0;
              for (let axisIdx = 0; axisIdx < rank + 1; axisIdx++) {
                if (axisIdx === axis) {
                  dstCoords[axisIdx] = tensorIndex;
                } else {
                  dstCoords[axisIdx] = coords[cursor++];
                }
              }
              const dstIndex = flattenIndex(dstCoords, out.strides);
              tensor.grad[i] += out.grad[dstIndex];
            }
          });
        }
      });
    }

    return out;
  }
}
