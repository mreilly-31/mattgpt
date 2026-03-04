import fs from "node:fs";

export const readTextFile = (
  filepath: string,
  maxBytes?: number | null
): string => {
  if (maxBytes && maxBytes > 0) {
    const fd = fs.openSync(filepath, "r");
    try {
      const buffer = Buffer.allocUnsafe(maxBytes);
      const bytesRead = fs.readSync(fd, buffer, 0, maxBytes, 0);
      return buffer.subarray(0, bytesRead).toString("utf8");
    } finally {
      fs.closeSync(fd);
    }
  }
  return fs.readFileSync(filepath, "utf8");
};
