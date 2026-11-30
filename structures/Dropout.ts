/**
 * Dropout is used by models to prevent overfitting during training.
 * Specific neurons can be relied upon too heavily when minimizing loss. this leads to memorization
 * 
 * Dropout randomly disables neurons during training to enfore redundancy.
 * 
 * during training, we randomly set some activations to 0 and rescale outputs to keep expectations constant
 * 
 * during inference, do nothing
 * 
 * let x = input activation, p = dropout probability
 * the mask becomes
 *  m_i = 0 p% of the time, 1 (1-p)% of the time
 * then scale the matrix by 1-p to maintain magnitude
 */

import { ModelComponent } from "./ModelComponent";
import { Tensor } from "./Tensor";

export class Dropout extends ModelComponent {
  p: number;

  constructor(p = 0.5) {
    super();
    if (p < 0 || p >= 1) {
      throw new Error("Dropout probability must be in [0, 1)");
    }
    this.p = p;
  }

  train(): this {
    return super.train();
  }

  eval(): this {
    return super.eval();
  }

  forward(x: Tensor): Tensor {
    if (!this.training || this.p === 0) {
      return x;
    }

    const keepProb = 1 - this.p;
    const scale = 1 / keepProb;
    const threshold = Math.floor(keepProb * 4294967296);
    const seed = ((Math.random() * 0xffffffff) >>> 0) || 0x6d2b79f5;

    const out = new Tensor(x.shape, {
      requiresGrad: x.requiresGrad,
      tape: x.tape
    });
    const inData = x.data;
    const outData = out.data;
    const size = x.size;
    let rng = seed;
    for (let i = 0; i < size; i++) {
      rng ^= rng << 13;
      rng ^= rng >>> 17;
      rng ^= rng << 5;
      outData[i] = (rng >>> 0) < threshold ? inData[i] * scale : 0;
    }

    if (x.requiresGrad && x.tape) {
      x.tape.add({
        backward: () => {
          const inGrad = x.grad;
          const outGrad = out.grad;
          let bRng = seed;
          for (let i = 0; i < size; i++) {
            bRng ^= bRng << 13;
            bRng ^= bRng >>> 17;
            bRng ^= bRng << 5;
            if ((bRng >>> 0) < threshold) {
              inGrad[i] += outGrad[i] * scale;
            }
          }
        }
      });
    }
    return out;
  }

  parameters(): Tensor[] {
    return [];
  }
}
