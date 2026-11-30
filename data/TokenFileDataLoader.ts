import fs from "node:fs";
import { Tensor } from "../structures";

export class TokenFileDataLoader {
  private fd: number;
  private sampleBuffer: Buffer;
  private inputData: Float32Array;
  private targetData: Float32Array;
  private inputs: Tensor;
  private targets: Tensor;

  constructor(
    private dataPath: string,
    private tokenCount: number,
    private contextLength: number,
    private batchSize: number,
    private startToken = 0,
    private endToken?: number
  ) {
    this.fd = fs.openSync(this.dataPath, "r");
    this.sampleBuffer = Buffer.allocUnsafe((this.contextLength + 1) * 4);
    this.inputData = new Float32Array(this.batchSize * this.contextLength);
    this.targetData = new Float32Array(this.batchSize * this.contextLength);
    this.inputs = new Tensor(
      [this.batchSize, this.contextLength],
      { data: this.inputData, reuseData: true }
    );
    this.targets = new Tensor(
      [this.batchSize, this.contextLength],
      { data: this.targetData, reuseData: true }
    );
  }

  nextBatch(fixedStart?: number): { inputs: Tensor; targets: Tensor } {
    const effectiveEnd = this.endToken ?? this.tokenCount;
    const range = effectiveEnd - this.startToken;
    const maxStart = range - this.contextLength - 1;
    if (maxStart < 0) {
      throw new Error("Dataset is too small for the chosen context length.");
    }
    for (let b = 0; b < this.batchSize; b++) {
      const start =
        fixedStart === undefined
          ? Math.floor(Math.random() * (maxStart + 1))
          : Math.min(fixedStart, maxStart);
      const absoluteStart = this.startToken + start;
      const bytesRead = fs.readSync(
        this.fd,
        this.sampleBuffer,
        0,
        (this.contextLength + 1) * 4,
        absoluteStart * 4
      );
      if (bytesRead < (this.contextLength + 1) * 4) {
        throw new Error("Failed to read enough tokens for batch sample.");
      }
      const tokenView = new Uint32Array(
        this.sampleBuffer.buffer,
        this.sampleBuffer.byteOffset,
        this.contextLength + 1
      );
      for (let t = 0; t < this.contextLength; t++) {
        const idx = b * this.contextLength + t;
        this.inputData[idx] = tokenView[t];
        this.targetData[idx] = tokenView[t + 1];
      }
    }
    return { inputs: this.inputs, targets: this.targets };
  }

  close(): void {
    fs.closeSync(this.fd);
  }
}
