// Runs the face models with ONNX Runtime Web, off the page's thread. src/web.rs posts
// `{ id, load }` or `{ id, run, bytes, dims, gain, offset }` and gets `{ id, answer }` or
// `{ id, error, download }` back, where `download` says that a file didn't arrive. A load also
// posts `{ id, progress }` as bytes come in. Everything is loaded from this script's own folder.
import * as ort from "./ort.wasm.min.mjs";

// More threads need cross origin isolation, which the page doesn't ask for.
ort.env.wasm.numThreads = 1;
const folder = new URL("./", import.meta.url).href;
ort.env.wasm.wasmPaths = folder;
// PicoDet loads with a warning for each of its weights, so only errors are logged.
const options = { executionProviders: ["wasm"], logSeverityLevel: 3 };

const sessions = new Map();

async function fetchFile(id, name) {
  const response = await fetch(folder + name, { priority: "low" });
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  const report = new TransformStream({
    transform(bytes, out) {
      postMessage({ id, progress: bytes.length });
      out.enqueue(bytes);
    },
  });
  const body = new Response(response.body.pipeThrough(report));
  return new Uint8Array(await body.arrayBuffer());
}

// A model's bytes. The first call also gets the runtime, which would download without progress.
async function download(id, name) {
  try {
    const model = await fetchFile(id, `${name}.onnx`);
    if (!ort.env.wasm.wasmBinary) {
      await import(`${folder}ort-wasm-simd-threaded.mjs`);
      ort.env.wasm.wasmBinary = await fetchFile(id, "ort-wasm-simd-threaded.wasm");
    }
    return model;
  } catch (error) {
    throw Object.assign(new Error(String(error?.message ?? error)), { download: true });
  }
}

async function load(name, model) {
  sessions.set(name, await ort.InferenceSession.create(model, options));
  return {};
}

// A byte `b` of plane `p`, of as many equal planes as `gain` is long, becomes
// `b * gain[p] + offset[p]`.
async function run({ run: name, bytes, dims, gain, offset }) {
  const input = new Float32Array(bytes.length);
  const plane = bytes.length / gain.length;
  for (let p = 0; p < gain.length; p++) {
    const [scale, shift] = [gain[p], offset[p]];
    for (let i = p * plane; i < (p + 1) * plane; i++) input[i] = bytes[i] * scale + shift;
  }
  const session = sessions.get(name);
  const started = performance.now();
  const results = await session.run({
    [session.inputNames[0]]: new ort.Tensor("float32", input, dims),
  });
  const ms = performance.now() - started;
  const names = [...session.outputNames];
  return { names, outputs: names.map((output) => results[output].data), ms };
}

// ONNX Runtime's wasm build runs one session at a time.
let last = Promise.resolve();

function inTurn(work) {
  const done = last.then(work);
  last = done.catch(() => {});
  return done;
}

// A download takes no turn, so runs go on during a slow one.
async function answer(data) {
  if (!data.load) return inTurn(() => run(data));
  const model = await download(data.id, data.load);
  return inTurn(() => load(data.load, model));
}

onmessage = async ({ data }) => {
  try {
    const result = await answer(data);
    const buffers = (result.outputs ?? []).map((output) => output.buffer);
    postMessage({ id: data.id, answer: result }, buffers);
  } catch (error) {
    const download = Boolean(error?.download);
    postMessage({ id: data.id, error: String(error?.message ?? error), download });
  }
};
