import fs from "node:fs";
import path from "node:path";
import { WASI } from "node:wasi";

type WasmExports = {
  memory: WebAssembly.Memory;
  alloc: (size: number) => number;
  reset_heap: () => void;
  matmul_f32: (
    aPtr: number,
    bPtr: number,
    outPtr: number,
    m: number,
    k: number,
    n: number
  ) => void;
  matmul_backward_f32: (
    aPtr: number,
    bPtr: number,
    outGradPtr: number,
    aGradPtr: number,
    bGradPtr: number,
    m: number,
    k: number,
    n: number
  ) => void;
  layernorm_f32: (
    aPtr: number,
    gammaPtr: number,
    betaPtr: number,
    outPtr: number,
    rows: number,
    axisSize: number,
    eps: number,
    useGamma: number,
    useBeta: number
  ) => void;
  layernorm_backward_f32: (
    aPtr: number,
    gammaPtr: number,
    outGradPtr: number,
    inGradPtr: number,
    gammaGradPtr: number,
    betaGradPtr: number,
    rows: number,
    axisSize: number,
    eps: number,
    useGamma: number,
    useBeta: number,
    needInGrad: number,
    needGammaGrad: number,
    needBetaGrad: number
  ) => void;
  cross_entropy_f32: (
    logitsPtr: number,
    targetsPtr: number,
    rows: number,
    cols: number,
    outPtr: number
  ) => void;
  cross_entropy_backward_f32: (
    logitsPtr: number,
    targetsPtr: number,
    logitsGradPtr: number,
    rows: number,
    cols: number
  ) => void;
  matmul_bias_act_f32: (
    aPtr: number,
    bPtr: number,
    biasPtr: number,
    outPtr: number,
    m: number,
    k: number,
    n: number,
    activation: number
  ) => void;
  matmul_bias_act_backward_f32: (
    aPtr: number,
    bPtr: number,
    biasPtr: number,
    outGradPtr: number,
    aGradPtr: number,
    bGradPtr: number,
    biasGradPtr: number,
    m: number,
    k: number,
    n: number,
    activation: number,
    needAGrad: number,
    needBGrad: number,
    needBiasGrad: number
  ) => void;
  attention_fwd_f32: (
    qPtr: number,
    kPtr: number,
    vPtr: number,
    maskPtr: number,
    outPtr: number,
    batch: number,
    tokens: number,
    heads: number,
    headDim: number,
    useMask: number
  ) => void;
  attention_bwd_f32: (
    qPtr: number,
    kPtr: number,
    vPtr: number,
    maskPtr: number,
    outGradPtr: number,
    qGradPtr: number,
    kGradPtr: number,
    vGradPtr: number,
    batch: number,
    tokens: number,
    heads: number,
    headDim: number,
    needQGrad: number,
    needKGrad: number,
    needVGrad: number,
    useMask: number
  ) => void;
  adamw_f32: (
    paramPtr: number,
    gradPtr: number,
    mPtr: number,
    vPtr: number,
    size: number,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    biasCorrection1: number,
    biasCorrection2: number
  ) => void;
};

export class WasmMatmul {
  private static instance: WasmMatmul | null = null;
  private exports: WasmExports;

  private constructor(exports: WasmExports) {
    this.exports = exports;
  }

  private ensureMemory(bytesNeeded: number): void {
    const memory = this.exports.memory;
    const current = memory.buffer.byteLength;
    if (bytesNeeded <= current) return;
    const pageSize = 65536;
    const pages = Math.ceil((bytesNeeded - current) / pageSize);
    memory.grow(pages);
  }

  private static resolveExport<T extends keyof WasmExports>(
    exports: Record<string, unknown>,
    name: T
  ): WasmExports[T] {
    const direct = exports[name] as WasmExports[T] | undefined;
    if (direct) return direct;
    const underscored = exports[`_${name}`] as WasmExports[T] | undefined;
    if (underscored) return underscored;
    throw new Error(`Missing WASM export: ${name}`);
  }

  static loadSync(wasmPath?: string): WasmMatmul {
    const resolved =
      wasmPath ??
      path.join(process.cwd(), "wasm", "matmul.wasm");
    const buffer = fs.readFileSync(resolved);
    const module = new WebAssembly.Module(buffer);
    const wasi = new WASI({ version: "preview1" });
    const instance = new WebAssembly.Instance(module, {
      env: {
        // Emscripten standalone WASM expects this import even without a main.
        __main_argc_argv: () => 0
      },
      wasi_snapshot_preview1: wasi.wasiImport
    });
    if ("_start" in instance.exports) {
      wasi.start(instance);
    } else {
      wasi.initialize(instance);
    }
    const rawExports = instance.exports as Record<string, unknown>;
    const exports = {
      memory: WasmMatmul.resolveExport(rawExports, "memory"),
      alloc: WasmMatmul.resolveExport(rawExports, "alloc"),
      reset_heap: WasmMatmul.resolveExport(rawExports, "reset_heap"),
      matmul_f32: WasmMatmul.resolveExport(rawExports, "matmul_f32"),
      matmul_backward_f32: WasmMatmul.resolveExport(
        rawExports,
        "matmul_backward_f32"
      ),
      layernorm_f32: WasmMatmul.resolveExport(rawExports, "layernorm_f32"),
      layernorm_backward_f32: WasmMatmul.resolveExport(
        rawExports,
        "layernorm_backward_f32"
      ),
      cross_entropy_f32: WasmMatmul.resolveExport(
        rawExports,
        "cross_entropy_f32"
      ),
      cross_entropy_backward_f32: WasmMatmul.resolveExport(
        rawExports,
        "cross_entropy_backward_f32"
      ),
      matmul_bias_act_f32: WasmMatmul.resolveExport(
        rawExports,
        "matmul_bias_act_f32"
      ),
      matmul_bias_act_backward_f32: WasmMatmul.resolveExport(
        rawExports,
        "matmul_bias_act_backward_f32"
      ),
      attention_fwd_f32: WasmMatmul.resolveExport(
        rawExports,
        "attention_fwd_f32"
      ),
      attention_bwd_f32: WasmMatmul.resolveExport(
        rawExports,
        "attention_bwd_f32"
      ),
      adamw_f32: WasmMatmul.resolveExport(rawExports, "adamw_f32")
    } as WasmExports;
    WasmMatmul.instance = new WasmMatmul(exports);
    return WasmMatmul.instance;
  }

  static get(): WasmMatmul | null {
    return WasmMatmul.instance;
  }

  matmul(
    a: Float32Array,
    b: Float32Array,
    out: Float32Array,
    m: number,
    k: number,
    n: number
  ): void {
    this.exports.reset_heap();
    const aBytes = a.byteLength;
    const bBytes = b.byteLength;
    const outBytes = out.byteLength;
    const aPtr = this.exports.alloc(aBytes);
    const bPtr = this.exports.alloc(bBytes);
    const outPtr = this.exports.alloc(outBytes);
    const requiredBytes = Math.max(
      aPtr + aBytes,
      bPtr + bBytes,
      outPtr + outBytes
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    memF32.set(b, bPtr / 4);
    memF32.fill(0, outPtr / 4, outPtr / 4 + out.length);
    this.exports.matmul_f32(aPtr, bPtr, outPtr, m, k, n);
    out.set(memF32.subarray(outPtr / 4, outPtr / 4 + out.length));
  }

  matmulBackward(
    a: Float32Array,
    b: Float32Array,
    outGrad: Float32Array,
    aGrad: Float32Array,
    bGrad: Float32Array,
    m: number,
    k: number,
    n: number
  ): void {
    this.exports.reset_heap();
    const aBytes = a.byteLength;
    const bBytes = b.byteLength;
    const outGradBytes = outGrad.byteLength;
    const aGradBytes = aGrad.byteLength;
    const bGradBytes = bGrad.byteLength;
    const aPtr = this.exports.alloc(aBytes);
    const bPtr = this.exports.alloc(bBytes);
    const outGradPtr = this.exports.alloc(outGradBytes);
    const aGradPtr = this.exports.alloc(aGradBytes);
    const bGradPtr = this.exports.alloc(bGradBytes);
    const requiredBytes = Math.max(
      aPtr + aBytes,
      bPtr + bBytes,
      outGradPtr + outGradBytes,
      aGradPtr + aGradBytes,
      bGradPtr + bGradBytes
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    memF32.set(b, bPtr / 4);
    memF32.set(outGrad, outGradPtr / 4);
    memF32.set(aGrad, aGradPtr / 4);
    memF32.set(bGrad, bGradPtr / 4);
    this.exports.matmul_backward_f32(
      aPtr,
      bPtr,
      outGradPtr,
      aGradPtr,
      bGradPtr,
      m,
      k,
      n
    );
    aGrad.set(memF32.subarray(aGradPtr / 4, aGradPtr / 4 + aGrad.length));
    bGrad.set(memF32.subarray(bGradPtr / 4, bGradPtr / 4 + bGrad.length));
  }

  layerNorm(
    a: Float32Array,
    gamma: Float32Array | null,
    beta: Float32Array | null,
    out: Float32Array,
    rows: number,
    axisSize: number,
    eps: number
  ): void {
    const useGamma = gamma ? 1 : 0;
    const useBeta = beta ? 1 : 0;
    this.exports.reset_heap();
    const aPtr = this.exports.alloc(a.byteLength);
    const gammaPtr = useGamma ? this.exports.alloc(gamma!.byteLength) : 0;
    const betaPtr = useBeta ? this.exports.alloc(beta!.byteLength) : 0;
    const outPtr = this.exports.alloc(out.byteLength);
    const requiredBytes = Math.max(
      aPtr + a.byteLength,
      gammaPtr + (useGamma ? gamma!.byteLength : 0),
      betaPtr + (useBeta ? beta!.byteLength : 0),
      outPtr + out.byteLength
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    if (useGamma) memF32.set(gamma!, gammaPtr / 4);
    if (useBeta) memF32.set(beta!, betaPtr / 4);
    memF32.fill(0, outPtr / 4, outPtr / 4 + out.length);
    this.exports.layernorm_f32(
      aPtr,
      gammaPtr,
      betaPtr,
      outPtr,
      rows,
      axisSize,
      eps,
      useGamma,
      useBeta
    );
    out.set(memF32.subarray(outPtr / 4, outPtr / 4 + out.length));
  }

  layerNormBackward(
    a: Float32Array,
    gamma: Float32Array | null,
    outGrad: Float32Array,
    inGrad: Float32Array,
    gammaGrad: Float32Array | null,
    betaGrad: Float32Array | null,
    rows: number,
    axisSize: number,
    eps: number,
    needInGrad: boolean,
    needGammaGrad: boolean,
    needBetaGrad: boolean
  ): void {
    const useGamma = gamma ? 1 : 0;
    const useBeta = 0;
    this.exports.reset_heap();
    const aPtr = this.exports.alloc(a.byteLength);
    const gammaPtr = useGamma ? this.exports.alloc(gamma!.byteLength) : 0;
    const outGradPtr = this.exports.alloc(outGrad.byteLength);
    const inGradPtr = this.exports.alloc(inGrad.byteLength);
    const gammaGradPtr = needGammaGrad
      ? this.exports.alloc(gammaGrad!.byteLength)
      : 0;
    const betaGradPtr = needBetaGrad
      ? this.exports.alloc(betaGrad!.byteLength)
      : 0;
    const requiredBytes = Math.max(
      aPtr + a.byteLength,
      gammaPtr + (useGamma ? gamma!.byteLength : 0),
      outGradPtr + outGrad.byteLength,
      inGradPtr + inGrad.byteLength,
      gammaGradPtr + (needGammaGrad ? gammaGrad!.byteLength : 0),
      betaGradPtr + (needBetaGrad ? betaGrad!.byteLength : 0)
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    if (useGamma) memF32.set(gamma!, gammaPtr / 4);
    memF32.set(outGrad, outGradPtr / 4);
    memF32.set(inGrad, inGradPtr / 4);
    if (needGammaGrad) memF32.set(gammaGrad!, gammaGradPtr / 4);
    if (needBetaGrad) memF32.set(betaGrad!, betaGradPtr / 4);
    this.exports.layernorm_backward_f32(
      aPtr,
      gammaPtr,
      outGradPtr,
      inGradPtr,
      gammaGradPtr,
      betaGradPtr,
      rows,
      axisSize,
      eps,
      useGamma,
      useBeta,
      needInGrad ? 1 : 0,
      needGammaGrad ? 1 : 0,
      needBetaGrad ? 1 : 0
    );
    if (needInGrad) {
      inGrad.set(memF32.subarray(inGradPtr / 4, inGradPtr / 4 + inGrad.length));
    }
    if (needGammaGrad) {
      gammaGrad!.set(
        memF32.subarray(gammaGradPtr / 4, gammaGradPtr / 4 + gammaGrad!.length)
      );
    }
    if (needBetaGrad) {
      betaGrad!.set(
        memF32.subarray(betaGradPtr / 4, betaGradPtr / 4 + betaGrad!.length)
      );
    }
  }

  crossEntropy(
    logits: Float32Array,
    targets: Float32Array,
    rows: number,
    cols: number
  ): number {
    this.exports.reset_heap();
    const logitsPtr = this.exports.alloc(logits.byteLength);
    const targetsPtr = this.exports.alloc(targets.byteLength);
    const outPtr = this.exports.alloc(4);
    const requiredBytes = Math.max(
      logitsPtr + logits.byteLength,
      targetsPtr + targets.byteLength,
      outPtr + 4
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(logits, logitsPtr / 4);
    memF32.set(targets, targetsPtr / 4);
    memF32[outPtr / 4] = 0;
    this.exports.cross_entropy_f32(logitsPtr, targetsPtr, rows, cols, outPtr);
    return memF32[outPtr / 4];
  }

  crossEntropyBackward(
    logits: Float32Array,
    targets: Float32Array,
    logitsGrad: Float32Array,
    rows: number,
    cols: number
  ): void {
    this.exports.reset_heap();
    const logitsPtr = this.exports.alloc(logits.byteLength);
    const targetsPtr = this.exports.alloc(targets.byteLength);
    const logitsGradPtr = this.exports.alloc(logitsGrad.byteLength);
    const requiredBytes = Math.max(
      logitsPtr + logits.byteLength,
      targetsPtr + targets.byteLength,
      logitsGradPtr + logitsGrad.byteLength
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(logits, logitsPtr / 4);
    memF32.set(targets, targetsPtr / 4);
    memF32.set(logitsGrad, logitsGradPtr / 4);
    this.exports.cross_entropy_backward_f32(
      logitsPtr,
      targetsPtr,
      logitsGradPtr,
      rows,
      cols
    );
    logitsGrad.set(
      memF32.subarray(
        logitsGradPtr / 4,
        logitsGradPtr / 4 + logitsGrad.length
      )
    );
  }

  matmulBiasAct(
    a: Float32Array,
    b: Float32Array,
    bias: Float32Array,
    out: Float32Array,
    m: number,
    k: number,
    n: number,
    activation: number
  ): void {
    this.exports.reset_heap();
    const aPtr = this.exports.alloc(a.byteLength);
    const bPtr = this.exports.alloc(b.byteLength);
    const biasPtr = this.exports.alloc(bias.byteLength);
    const outPtr = this.exports.alloc(out.byteLength);
    const requiredBytes = Math.max(
      aPtr + a.byteLength,
      bPtr + b.byteLength,
      biasPtr + bias.byteLength,
      outPtr + out.byteLength
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    memF32.set(b, bPtr / 4);
    memF32.set(bias, biasPtr / 4);
    memF32.fill(0, outPtr / 4, outPtr / 4 + out.length);
    this.exports.matmul_bias_act_f32(
      aPtr,
      bPtr,
      biasPtr,
      outPtr,
      m,
      k,
      n,
      activation
    );
    out.set(memF32.subarray(outPtr / 4, outPtr / 4 + out.length));
  }

  matmulBiasActBackward(
    a: Float32Array,
    b: Float32Array,
    bias: Float32Array,
    outGrad: Float32Array,
    aGrad: Float32Array,
    bGrad: Float32Array,
    biasGrad: Float32Array,
    m: number,
    k: number,
    n: number,
    activation: number,
    needAGrad: boolean,
    needBGrad: boolean,
    needBiasGrad: boolean
  ): void {
    this.exports.reset_heap();
    const aPtr = this.exports.alloc(a.byteLength);
    const bPtr = this.exports.alloc(b.byteLength);
    const biasPtr = this.exports.alloc(bias.byteLength);
    const outGradPtr = this.exports.alloc(outGrad.byteLength);
    const aGradPtr = needAGrad ? this.exports.alloc(aGrad.byteLength) : 0;
    const bGradPtr = needBGrad ? this.exports.alloc(bGrad.byteLength) : 0;
    const biasGradPtr = needBiasGrad
      ? this.exports.alloc(biasGrad.byteLength)
      : 0;
    const requiredBytes = Math.max(
      aPtr + a.byteLength,
      bPtr + b.byteLength,
      biasPtr + bias.byteLength,
      outGradPtr + outGrad.byteLength,
      aGradPtr + (needAGrad ? aGrad.byteLength : 0),
      bGradPtr + (needBGrad ? bGrad.byteLength : 0),
      biasGradPtr + (needBiasGrad ? biasGrad.byteLength : 0)
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(a, aPtr / 4);
    memF32.set(b, bPtr / 4);
    memF32.set(bias, biasPtr / 4);
    memF32.set(outGrad, outGradPtr / 4);
    if (needAGrad) memF32.set(aGrad, aGradPtr / 4);
    if (needBGrad) memF32.set(bGrad, bGradPtr / 4);
    if (needBiasGrad) memF32.set(biasGrad, biasGradPtr / 4);
    this.exports.matmul_bias_act_backward_f32(
      aPtr,
      bPtr,
      biasPtr,
      outGradPtr,
      aGradPtr,
      bGradPtr,
      biasGradPtr,
      m,
      k,
      n,
      activation,
      needAGrad ? 1 : 0,
      needBGrad ? 1 : 0,
      needBiasGrad ? 1 : 0
    );
    if (needAGrad) {
      aGrad.set(memF32.subarray(aGradPtr / 4, aGradPtr / 4 + aGrad.length));
    }
    if (needBGrad) {
      bGrad.set(memF32.subarray(bGradPtr / 4, bGradPtr / 4 + bGrad.length));
    }
    if (needBiasGrad) {
      biasGrad.set(
        memF32.subarray(biasGradPtr / 4, biasGradPtr / 4 + biasGrad.length)
      );
    }
  }

  attentionForward(
    q: Float32Array,
    k: Float32Array,
    v: Float32Array,
    mask: Float32Array | null,
    out: Float32Array,
    batch: number,
    tokens: number,
    heads: number,
    headDim: number
  ): void {
    const useMask = mask ? 1 : 0;
    this.exports.reset_heap();
    const qPtr = this.exports.alloc(q.byteLength);
    const kPtr = this.exports.alloc(k.byteLength);
    const vPtr = this.exports.alloc(v.byteLength);
    const maskPtr = useMask ? this.exports.alloc(mask!.byteLength) : 0;
    const outPtr = this.exports.alloc(out.byteLength);
    const requiredBytes = Math.max(
      qPtr + q.byteLength,
      kPtr + k.byteLength,
      vPtr + v.byteLength,
      maskPtr + (useMask ? mask!.byteLength : 0),
      outPtr + out.byteLength
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(q, qPtr / 4);
    memF32.set(k, kPtr / 4);
    memF32.set(v, vPtr / 4);
    if (useMask) memF32.set(mask!, maskPtr / 4);
    memF32.fill(0, outPtr / 4, outPtr / 4 + out.length);
    this.exports.attention_fwd_f32(
      qPtr,
      kPtr,
      vPtr,
      maskPtr,
      outPtr,
      batch,
      tokens,
      heads,
      headDim,
      useMask
    );
    out.set(memF32.subarray(outPtr / 4, outPtr / 4 + out.length));
  }

  attentionBackward(
    q: Float32Array,
    k: Float32Array,
    v: Float32Array,
    mask: Float32Array | null,
    outGrad: Float32Array,
    qGrad: Float32Array,
    kGrad: Float32Array,
    vGrad: Float32Array,
    batch: number,
    tokens: number,
    heads: number,
    headDim: number,
    needQGrad: boolean,
    needKGrad: boolean,
    needVGrad: boolean
  ): void {
    const useMask = mask ? 1 : 0;
    this.exports.reset_heap();
    const qPtr = this.exports.alloc(q.byteLength);
    const kPtr = this.exports.alloc(k.byteLength);
    const vPtr = this.exports.alloc(v.byteLength);
    const maskPtr = useMask ? this.exports.alloc(mask!.byteLength) : 0;
    const outGradPtr = this.exports.alloc(outGrad.byteLength);
    const qGradPtr = needQGrad ? this.exports.alloc(qGrad.byteLength) : 0;
    const kGradPtr = needKGrad ? this.exports.alloc(kGrad.byteLength) : 0;
    const vGradPtr = needVGrad ? this.exports.alloc(vGrad.byteLength) : 0;
    const requiredBytes = Math.max(
      qPtr + q.byteLength,
      kPtr + k.byteLength,
      vPtr + v.byteLength,
      maskPtr + (useMask ? mask!.byteLength : 0),
      outGradPtr + outGrad.byteLength,
      qGradPtr + (needQGrad ? qGrad.byteLength : 0),
      kGradPtr + (needKGrad ? kGrad.byteLength : 0),
      vGradPtr + (needVGrad ? vGrad.byteLength : 0)
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(q, qPtr / 4);
    memF32.set(k, kPtr / 4);
    memF32.set(v, vPtr / 4);
    if (useMask) memF32.set(mask!, maskPtr / 4);
    memF32.set(outGrad, outGradPtr / 4);
    if (needQGrad) memF32.set(qGrad, qGradPtr / 4);
    if (needKGrad) memF32.set(kGrad, kGradPtr / 4);
    if (needVGrad) memF32.set(vGrad, vGradPtr / 4);
    this.exports.attention_bwd_f32(
      qPtr,
      kPtr,
      vPtr,
      maskPtr,
      outGradPtr,
      qGradPtr,
      kGradPtr,
      vGradPtr,
      batch,
      tokens,
      heads,
      headDim,
      needQGrad ? 1 : 0,
      needKGrad ? 1 : 0,
      needVGrad ? 1 : 0,
      useMask
    );
    if (needQGrad) {
      qGrad.set(memF32.subarray(qGradPtr / 4, qGradPtr / 4 + qGrad.length));
    }
    if (needKGrad) {
      kGrad.set(memF32.subarray(kGradPtr / 4, kGradPtr / 4 + kGrad.length));
    }
    if (needVGrad) {
      vGrad.set(memF32.subarray(vGradPtr / 4, vGradPtr / 4 + vGrad.length));
    }
  }

  adamwStep(
    param: Float32Array,
    grad: Float32Array,
    m: Float32Array,
    v: Float32Array,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    biasCorrection1: number,
    biasCorrection2: number
  ): void {
    this.exports.reset_heap();
    const paramPtr = this.exports.alloc(param.byteLength);
    const gradPtr = this.exports.alloc(grad.byteLength);
    const mPtr = this.exports.alloc(m.byteLength);
    const vPtr = this.exports.alloc(v.byteLength);
    const requiredBytes = Math.max(
      paramPtr + param.byteLength,
      gradPtr + grad.byteLength,
      mPtr + m.byteLength,
      vPtr + v.byteLength
    );
    this.ensureMemory(requiredBytes);
    const memF32 = new Float32Array(this.exports.memory.buffer);
    memF32.set(param, paramPtr / 4);
    memF32.set(grad, gradPtr / 4);
    memF32.set(m, mPtr / 4);
    memF32.set(v, vPtr / 4);
    this.exports.adamw_f32(
      paramPtr,
      gradPtr,
      mPtr,
      vPtr,
      param.length,
      lr,
      beta1,
      beta2,
      eps,
      weightDecay,
      biasCorrection1,
      biasCorrection2
    );
    param.set(memF32.subarray(paramPtr / 4, paramPtr / 4 + param.length));
    m.set(memF32.subarray(mPtr / 4, mPtr / 4 + m.length));
    v.set(memF32.subarray(vPtr / 4, vPtr / 4 + v.length));
  }
}
