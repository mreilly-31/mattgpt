import { Tensor } from "./Tensor";

type AdamWState = {
  m: Float32Array;
  v: Float32Array;
};

/*
  * AdamW Implementation
  * Given a Tensor
  * For each param
  * get the gradient
  * update the first moment
  *   m_t = B_1 * m_t-1 + (1 - B_1)*grad 
  * update second moment
  *   v_t = B_2 * v_t-1 + (1 - B_2)*grad**2
  * perform bias correction
  *   m_hat = m_t / (1 - B_1)
  *   v_hat = v_t / (1 - B_2)
  * update the param
*/

export class AdamW {
  public readonly optimizerState: WeakMap<Tensor, AdamWState>;      // weak map to allow atale values to be GC 



}
