import { ninf, ones, triu } from "../matt-torch";
import { Dropout } from "./Dropout";
import { Linear } from "./Linear";
import { ModelComponent } from "./ModelComponent";
import { Tape, Tensor } from "./Tensor";
import { WasmMatmul } from "./WasmMatmul";

interface MultiHeadAttentionConfig {
  dims_in: number;
  dims_out: number;
  context_length: number;
  dropout: number;
  num_heads: number;
  training: boolean;
  tape?: Tape;
  weightStd?: number;
  residProjStd?: number;
  zeroBias?: boolean;
}

export type MultiHeadAttentionCache = {
  keys: Tensor;
  values: Tensor;
};

type MultiHeadAttentionForwardResult = {
  output: Tensor;
  cache: MultiHeadAttentionCache;
};

export class MultiHeadAttention extends ModelComponent{
  dims_in: number;
  dims_out: number;
  context_length: number;
  dropout: Dropout;
  num_heads: number;
  head_dim: number;
  W_query: Linear;
  W_key: Linear;
  W_value: Linear;
  out_proj: Linear;
  mask: Tensor;
  training: boolean;

  constructor(params: MultiHeadAttentionConfig) {
    super();
    this.dims_in = params.dims_in;
    this.dims_out = params.dims_out;
    this.context_length = params.context_length;
    this.training = params.training;
    this.dropout = new Dropout(params.dropout);
    if (this.training) {
      this.dropout.train();
    }
    this.num_heads = params.num_heads;
    if (this.dims_out % this.num_heads !== 0) {
      throw new Error("dims_out must be divisible by num_heads");
    }
    this.head_dim = Math.trunc(params.dims_out / params.num_heads);
    const tape = params.tape;
    const baseInit =
      params.weightStd !== undefined || params.zeroBias !== undefined
        ? { weightStd: params.weightStd, zeroBias: params.zeroBias }
        : undefined;
    const projInit =
      params.residProjStd !== undefined || params.zeroBias !== undefined
        ? {
            weightStd: params.residProjStd ?? params.weightStd,
            zeroBias: params.zeroBias
          }
        : baseInit;
    this.W_query = new Linear(this.dims_in, this.dims_out, true, tape, baseInit);
    this.W_key = new Linear(this.dims_in, this.dims_out, true, tape, baseInit);
    this.W_value = new Linear(this.dims_in, this.dims_out, true, tape, baseInit);
    this.out_proj = new Linear(this.dims_out, this.dims_out, true, tape, projInit);
    this.mask = triu(ones([this.context_length, this.context_length], false), 1, false);
  }

  train(): this {
    this.training = true;
    this.dropout.train();
    this.W_query.train();
    this.W_key.train();
    this.W_value.train();
    this.out_proj.train();
    return this;
  }

  eval(): this {
    this.training = false;
    this.dropout.eval();
    this.W_query.eval();
    this.W_key.eval();
    this.W_value.eval();
    this.out_proj.eval();
    return this;
  }

  forward(x: Tensor): Tensor {
    return this.forwardWithCache(x).output;
  }

  forwardWithCache(
    x: Tensor,
    cache?: MultiHeadAttentionCache
  ): MultiHeadAttentionForwardResult {
    const [b, num_tokens, dims_in] = x.shape;

    const flatX = x.view([b * num_tokens, dims_in]);
    const keys = this.W_key.forward(flatX).view([b, num_tokens, this.dims_out]);
    const queries = this.W_query
      .forward(flatX)
      .view([b, num_tokens, this.dims_out]);
    const values = this.W_value
      .forward(flatX)
      .view([b, num_tokens, this.dims_out]);

    const q = queries.view([b, num_tokens, this.num_heads, this.head_dim]);
    const newKeys = keys.view([b, num_tokens, this.num_heads, this.head_dim]);
    const newValues = values.view([b, num_tokens, this.num_heads, this.head_dim]);
    const allKeys = cache ? Tensor.concat(1, [cache.keys, newKeys]) : newKeys;
    const allValues = cache
      ? Tensor.concat(1, [cache.values, newValues])
      : newValues;
    const nextCache: MultiHeadAttentionCache = {
      keys: allKeys,
      values: allValues
    };

    if (cache) {
      if (num_tokens !== 1) {
        throw new Error("Cached attention expects single-token input.");
      }
      let qT = q.transpose(1, 2);
      const kT = allKeys.transpose(1, 2);
      const vT = allValues.transpose(1, 2);
      let attnWeights = qT
        .matmul(kT.transpose(2, 3))
        .divScalar(this.head_dim ** 0.5)
        .softmax(-1);
      attnWeights = this.dropout.forward(attnWeights);

      let contextVector = attnWeights.matmul(vT).transpose(1, 2);
      contextVector = contextVector.view([b, num_tokens, this.dims_out]);
      contextVector = this.out_proj.forward(contextVector);
      return { output: contextVector, cache: nextCache };
    }

    const useWasm = process.env.WASM_ATTENTION !== "0";
    const dropoutActive = this.training && this.dropout.p > 0;
    if (useWasm) {
      const expected = [
        num_tokens * this.num_heads * this.head_dim,
        this.num_heads * this.head_dim,
        this.head_dim,
        1
      ];
      const isContiguous =
        q.strides.every((stride, idx) => stride === expected[idx]) &&
        newKeys.strides.every((stride, idx) => stride === expected[idx]) &&
        newValues.strides.every((stride, idx) => stride === expected[idx]);
      if (isContiguous) {
        const wasm = WasmMatmul.get();
        if (!wasm) {
          throw new Error("WASM attention requested but not initialized.");
        }
        const dropoutP = dropoutActive ? this.dropout.p : 0;
        const dropoutSeed = dropoutActive
          ? ((Math.random() * 0xffffffff) >>> 0) || 1
          : 0;
        const tape = (() => {
          const t = queries.tape ?? keys.tape ?? values.tape;
          if (queries.tape && t && queries.tape !== t) {
            throw new Error("Mixed tapes are not supported");
          }
          if (keys.tape && t && keys.tape !== t) {
            throw new Error("Mixed tapes are not supported");
          }
          if (values.tape && t && values.tape !== t) {
            throw new Error("Mixed tapes are not supported");
          }
          return t;
        })();
        const requiresGrad =
          queries.requiresGrad || keys.requiresGrad || values.requiresGrad;
        const out = new Tensor([b, num_tokens, this.num_heads, this.head_dim], {
          requiresGrad,
          tape
        });
        wasm.attentionForward(
          q.data,
          newKeys.data,
          newValues.data,
          null,
          out.data,
          b,
          num_tokens,
          this.num_heads,
          this.head_dim,
          dropoutSeed,
          dropoutP
        );
        if (requiresGrad && tape) {
          tape.add({
            backward: () => {
              wasm.attentionBackward(
                q.data,
                newKeys.data,
                newValues.data,
                null,
                out.grad,
                q.grad,
                newKeys.grad,
                newValues.grad,
                b,
                num_tokens,
                this.num_heads,
                this.head_dim,
                queries.requiresGrad,
                keys.requiresGrad,
                values.requiresGrad,
                dropoutSeed,
                dropoutP
              );
            }
          });
        }
        const context_vector = out
          .view([b, num_tokens, this.dims_out]);
        return { output: this.out_proj.forward(context_vector), cache: nextCache };
      }
    }

    let kT = newKeys;
    let qT = q;
    let vT = newValues;

    kT = kT.transpose(1, 2);
    qT = qT.transpose(1, 2);
    vT = vT.transpose(1, 2);

    let attn_scores = qT.matmul(kT.transpose(2, 3));
    let mask_fill = this.mask.slice(0, 0, num_tokens).slice(1, 0, num_tokens);
    attn_scores = attn_scores.add(mask_fill.mulScalar(ninf));

    let attn_weights = attn_scores
      .divScalar(this.head_dim ** 0.5)
      .softmax(-1);
    attn_weights = this.dropout.forward(attn_weights);

    let context_vector = attn_weights.matmul(vT).transpose(1, 2);
    context_vector = context_vector.view([b, num_tokens, this.dims_out]);
    context_vector = this.out_proj.forward(context_vector);

    return { output: context_vector, cache: nextCache };
  }

  parameters(): Tensor[] {
    return [
      ...this.W_query.parameters(),
      ...this.W_key.parameters(),
      ...this.W_value.parameters(),
      ...this.out_proj.parameters()
    ];
  }
}
