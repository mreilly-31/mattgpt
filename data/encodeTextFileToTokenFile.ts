import fs from "node:fs";
import { StringDecoder } from "node:string_decoder";
import { TikTokenizer } from "../tokenizers/TikTokenizer";

type EncodeTextFileOptions = {
  inputPath: string;
  outputPath: string;
  tokenizer: TikTokenizer;
  maxBytes?: number;
  chunkBytes?: number;
};

type EncodeTextFileResult = {
  tokenCount: number;
  bytesRead: number;
};

export const encodeTextFileToTokenFile = (
  options: EncodeTextFileOptions
): EncodeTextFileResult => {
  const chunkBytes = Math.max(
    64 * 1024,
    options.chunkBytes ??
      Number(process.env.TOKENIZE_CHUNK_BYTES ?? 1024 * 1024)
  );
  const inputFd = fs.openSync(options.inputPath, "r");
  const outputFd = fs.openSync(options.outputPath, "w");
  const readBuffer = Buffer.allocUnsafe(chunkBytes);
  const decoder = new StringDecoder("utf8");
  const maxBytes =
    options.maxBytes && options.maxBytes > 0
      ? options.maxBytes
      : Number.MAX_SAFE_INTEGER;

  let bytesReadTotal = 0;
  let tokenCount = 0;
  let lastProgressBytes = 0;
  const progressIntervalBytes = 128 * 1024 * 1024;

  const writeTokens = (text: string): void => {
    if (!text) return;
    const tokens = options.tokenizer.encode(text);
    if (tokens.length === 0) return;
    const tokenArray = Uint32Array.from(tokens);
    fs.writeSync(
      outputFd,
      Buffer.from(
        tokenArray.buffer,
        tokenArray.byteOffset,
        tokenArray.byteLength
      )
    );
    tokenCount += tokenArray.length;
  };

  try {
    while (bytesReadTotal < maxBytes) {
      const remaining = maxBytes - bytesReadTotal;
      const nextReadSize = Math.min(chunkBytes, remaining);
      const bytesRead = fs.readSync(
        inputFd,
        readBuffer,
        0,
        nextReadSize,
        bytesReadTotal
      );
      if (bytesRead <= 0) {
        break;
      }
      bytesReadTotal += bytesRead;
      const textChunk = decoder.write(readBuffer.subarray(0, bytesRead));
      writeTokens(textChunk);
      if (bytesReadTotal - lastProgressBytes >= progressIntervalBytes) {
        lastProgressBytes = bytesReadTotal;
        console.log(
          `[tokenizer] encoded ${Math.floor(bytesReadTotal / (1024 * 1024))}MB -> ${tokenCount} tokens`
        );
      }
    }
    writeTokens(decoder.end());
  } finally {
    fs.closeSync(inputFd);
    fs.closeSync(outputFd);
  }

  return {
    tokenCount,
    bytesRead: bytesReadTotal
  };
};
