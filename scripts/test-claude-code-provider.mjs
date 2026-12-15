#!/usr/bin/env node

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const ts = require('typescript');

// Transpile ai-provider.ts to CommonJS and load it (its settings-store import is type-only).
function loadAiProvider() {
  const src = fs.readFileSync(path.join(import.meta.dirname, '../src/main/ai-provider.ts'), 'utf8');
  const { outputText } = ts.transpileModule(src, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  });
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'sc-ai-')), 'ai-provider.cjs');
  fs.writeFileSync(file, outputText);
  return require(file);
}

// Fake `claude` that checks chat-only flags and echoes stdin back as stream-json deltas.
function installFakeClaude(script) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sc-claude-'));
  const bin = path.join(dir, 'claude');
  fs.writeFileSync(bin, `#!/usr/bin/env node\n${script}`, { mode: 0o755 });
  process.env.PATH = `${dir}${path.delimiter}${process.env.PATH}`;
  return bin;
}

const ai = loadAiProvider();
const config = { provider: 'claude-code', defaultModel: 'claude-code-haiku', enabled: true, llmEnabled: true };

test('buildClaudeCodePrompt inlines earlier turns', () => {
  assert.equal(ai.buildClaudeCodePrompt([{ role: 'user', content: 'hi' }]), 'hi');
  const prompt = ai.buildClaudeCodePrompt([
    { role: 'user', content: 'a' },
    { role: 'assistant', content: 'b' },
    { role: 'user', content: 'c' },
  ]);
  assert.match(prompt, /User: a\n\nAssistant: b/);
  assert.ok(prompt.endsWith('c'));
});

test('streams text deltas from the CLI and surfaces CLI errors', async () => {
  const bin = installFakeClaude(`
const args = process.argv.slice(2);
for (const flag of ['-p', '--include-partial-messages', '--no-session-persistence', '--strict-mcp-config']) {
  if (!args.includes(flag)) { console.error('missing ' + flag); process.exit(2); }
}
if (args[args.indexOf('--tools') + 1] !== '') { console.error('tools not disabled'); process.exit(2); }
const model = args[args.indexOf('--model') + 1];
let input = '';
process.stdin.on('data', (c) => (input += c));
process.stdin.on('end', () => {
  const out = (o) => console.log(JSON.stringify(o));
  out({ type: 'system', subtype: 'init' });
  if (input === 'fail') { out({ type: 'result', is_error: true, result: 'Not logged in' }); return; }
  for (const text of [model + ':', input]) {
    out({ type: 'stream_event', event: { type: 'content_block_delta', delta: { type: 'text_delta', text } } });
  }
  out({ type: 'result', is_error: false, result: 'done' });
});
`);
  assert.equal(ai.findClaudeCodeBinary(), bin);
  assert.equal(ai.isAIAvailable(config), true);

  let text = '';
  for await (const chunk of ai.streamAIChat(config, { messages: [{ role: 'user', content: 'hello' }] })) text += chunk;
  assert.equal(text, 'haiku:hello');

  await assert.rejects(async () => {
    for await (const _ of ai.streamAI(config, { prompt: 'fail' })) { /* drain */ }
  }, /Not logged in/);
});
