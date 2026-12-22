import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('..', import.meta.url));
const minimum = Number(process.env.MIN_TEST_RATIO ?? 2.0);

function walk(directory) {
  const files = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...walk(path));
    } else if (entry.isFile()) {
      files.push(path);
    }
  }
  return files;
}

function lineCount(path) {
  const text = readFileSync(path, 'utf8');
  if (text.length === 0) return 0;
  const newlines = text.match(/\n/g)?.length ?? 0;
  return newlines + (text.endsWith('\n') ? 0 : 1);
}

function sum(files) {
  return files.reduce((total, path) => total + lineCount(path), 0);
}

const sourceFiles = walk(join(root, 'src')).filter((path) => path.endsWith('.ts'));
const testRoot = join(root, 'tests');
const testFiles = existsSync(testRoot) ? walk(testRoot) : [];
const sourceLines = sum(sourceFiles);
const testLines = sum(testFiles);
const ratio = sourceLines === 0 ? 0 : testLines / sourceLines;

console.log(`source files: ${sourceFiles.length}`);
console.log(`source lines: ${sourceLines}`);
console.log(`test files: ${testFiles.length}`);
console.log(`test lines: ${testLines}`);
console.log(`test/source ratio: ${ratio.toFixed(2)}x (minimum ${minimum}x)`);

if (ratio < minimum) {
  console.error(
    `test line ratio ${ratio.toFixed(2)}x is below the required ${minimum}x ` +
      `(${testLines} test lines vs ${sourceLines} source lines)`,
  );
  process.exit(1);
}
