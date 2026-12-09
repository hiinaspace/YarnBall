import { WASI } from 'node:wasi';
import { readFileSync } from 'node:fs';
const [,, wasmPath, ...args] = process.argv;
const wasi = new WASI({ version: 'preview1', args: ['yb', ...args], env: process.env, preopens: { '.': '.' } });
const mod = await WebAssembly.compile(readFileSync(wasmPath));
const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
wasi.start(inst);
