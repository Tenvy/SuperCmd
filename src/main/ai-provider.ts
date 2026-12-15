/**
 * AI Provider — streaming LLM completions via OpenAI, Anthropic, Gemini, Ollama,
 * or the locally installed Claude Code CLI.
 *
 * Uses Node.js built-in modules — no npm dependencies.
 */

import * as https from 'https';
import * as http from 'http';
import * as os from 'os';
import * as path from 'path';
import * as readline from 'readline';
import { spawn } from 'child_process';
import { existsSync } from 'fs';
import type { AISettings } from './settings-store';

export interface AIRequestOptions {
  prompt: string;
  model?: string;
  creativity?: number; // 0-2 temperature
  systemPrompt?: string;
  signal?: AbortSignal;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface AIChatRequestOptions {
  messages: ChatMessage[];
  model?: string;
  creativity?: number;
  systemPrompt?: string;
  signal?: AbortSignal;
}

// ─── Model routing ────────────────────────────────────────────────────

interface ModelRoute {
  provider: 'openai' | 'anthropic' | 'gemini' | 'ollama' | 'lm-studio' | 'openai-compatible' | 'claude-code';
  modelId: string;
}

const MODEL_ROUTES: Record<string, ModelRoute> = {
  // OpenAI
  'openai-gpt-4o': { provider: 'openai', modelId: 'gpt-4o' },
  'openai-gpt-4o-mini': { provider: 'openai', modelId: 'gpt-4o-mini' },
  'openai-gpt-4-turbo': { provider: 'openai', modelId: 'gpt-4-turbo' },
  'openai-gpt-3.5-turbo': { provider: 'openai', modelId: 'gpt-3.5-turbo' },
  'openai-o1': { provider: 'openai', modelId: 'o1' },
  'openai-o1-mini': { provider: 'openai', modelId: 'o1-mini' },
  'openai-o3-mini': { provider: 'openai', modelId: 'o3-mini' },
  // Anthropic
  'anthropic-claude-opus': { provider: 'anthropic', modelId: 'claude-opus-4-7' },
  'anthropic-claude-sonnet': { provider: 'anthropic', modelId: 'claude-sonnet-4-6' },
  'anthropic-claude-haiku': { provider: 'anthropic', modelId: 'claude-haiku-4-5-20251001' },
  // Claude Code CLI (uses the local `claude` login, e.g. a Claude Pro/Max plan)
  'claude-code-opus': { provider: 'claude-code', modelId: 'opus' },
  'claude-code-sonnet': { provider: 'claude-code', modelId: 'sonnet' },
  'claude-code-haiku': { provider: 'claude-code', modelId: 'haiku' },
  // Google Gemini
  'gemini-gemini-2.5-pro': { provider: 'gemini', modelId: 'gemini-2.5-pro' },
  'gemini-gemini-2.5-flash': { provider: 'gemini', modelId: 'gemini-2.5-flash' },
  'gemini-gemini-2.5-flash-lite': { provider: 'gemini', modelId: 'gemini-2.5-flash-lite' },
  // Ollama (user-managed models)
  'ollama-llama3': { provider: 'ollama', modelId: 'llama3' },
  'ollama-mistral': { provider: 'ollama', modelId: 'mistral' },
  'ollama-codellama': { provider: 'ollama', modelId: 'codellama' },
};

function resolveModel(model: string | undefined, config: AISettings): ModelRoute {
  if (model && MODEL_ROUTES[model]) {
    return MODEL_ROUTES[model];
  }
  // If the model key is not in our routing table, strip provider prefix and route directly
  if (model) {
    // Order matters: check longer prefixes first to avoid partial matches
    const prefixes = ['openai-compatible-', 'lm-studio-', 'claude-code-', 'anthropic-', 'gemini-', 'ollama-', 'openai-'] as const;
    for (const prefix of prefixes) {
      if (model.startsWith(prefix)) {
        return { provider: prefix.slice(0, -1) as ModelRoute['provider'], modelId: model.slice(prefix.length) };
      }
    }
    return { provider: config.provider, modelId: model };
  }
  // Fallback to default model or provider default
  if (config.defaultModel) {
    if (MODEL_ROUTES[config.defaultModel]) {
      return MODEL_ROUTES[config.defaultModel];
    }
    // Handle dynamic model IDs (e.g. "ollama-llama3.2")
    // Order matters: check longer prefixes first to avoid partial matches
    const prefixes = ['openai-compatible-', 'lm-studio-', 'claude-code-', 'anthropic-', 'gemini-', 'ollama-', 'openai-'] as const;
    for (const prefix of prefixes) {
      if (config.defaultModel.startsWith(prefix)) {
        return { provider: prefix.slice(0, -1) as ModelRoute['provider'], modelId: config.defaultModel.slice(prefix.length) };
      }
    }
  }
  // Provider defaults
  const defaults: Record<string, string> = {
    openai: 'gpt-4o-mini',
    anthropic: 'claude-haiku-4-5-20251001',
    gemini: 'gemini-2.5-flash',
    ollama: 'llama3',
    'openai-compatible': config.openaiCompatibleModel?.trim() || 'gpt-4o',
    'lm-studio': config.lmStudioModel?.trim() || 'local-model',
    'claude-code': 'sonnet',
  };
  return { provider: config.provider, modelId: defaults[config.provider] || 'gpt-4o-mini' };
}

// ─── Model capability helpers ────────────────────────────────────────

// OpenAI reasoning models (o1, o1-mini, o1-preview, o3, o3-mini, o4-mini, …)
// reject the `temperature` parameter — they only support the default.
function isOpenAIReasoningModel(model: string): boolean {
  return /^o\d/i.test(model.trim());
}

// Newer Anthropic models (Opus 4.7+) reject the `temperature` parameter.
function anthropicSupportsTemperature(model: string): boolean {
  return !/^claude-opus-4-7/i.test(model.trim());
}

// ─── Availability check ──────────────────────────────────────────────

function hasProviderCredentials(provider: ModelRoute['provider'], config: AISettings): boolean {
  switch (provider) {
    case 'openai':
      return !!config.openaiApiKey;
    case 'anthropic':
      return !!config.anthropicApiKey;
    case 'gemini':
      return !!config.geminiApiKey;
    case 'ollama':
      return !!config.ollamaBaseUrl;
    case 'openai-compatible':
      return !!(config.openaiCompatibleBaseUrl && config.openaiCompatibleApiKey);
    case 'lm-studio':
      return !!config.lmStudioBaseUrl;
    case 'claude-code':
      return !!findClaudeCodeBinary();
    default:
      return false;
  }
}

export function isAIAvailable(config: AISettings): boolean {
  // Treat missing/legacy "enabled" as enabled by default.
  if (config.enabled === false) return false;
  if (config.llmEnabled === false) return false;

  // Availability should follow the effective model route (defaultModel can
  // point to a different provider than config.provider).
  const route = resolveModel(undefined, config);
  if (hasProviderCredentials(route.provider, config)) return true;

  // Fallback to configured provider in case defaultModel is invalid.
  return hasProviderCredentials(config.provider, config);
}

// ─── Streaming implementation ────────────────────────────────────────

export async function* streamAI(
  config: AISettings,
  options: AIRequestOptions
): AsyncGenerator<string> {
  const route = resolveModel(options.model, config);
  const temperature = options.creativity ?? 0.7;

  switch (route.provider) {
    case 'openai':
      yield* streamOpenAI(config.openaiApiKey, route.modelId, options.prompt, temperature, options.systemPrompt, options.signal);
      break;
    case 'anthropic':
      yield* streamAnthropic(config.anthropicApiKey, route.modelId, options.prompt, temperature, options.systemPrompt, options.signal);
      break;
    case 'gemini':
      yield* streamGemini(config.geminiApiKey, route.modelId, options.prompt, temperature, options.systemPrompt, options.signal);
      break;
    case 'ollama':
      yield* streamOllama(config.ollamaBaseUrl, route.modelId, options.prompt, temperature, options.systemPrompt, options.signal);
      break;
    case 'openai-compatible':
      yield* streamOpenAICompatible(
        config.openaiCompatibleBaseUrl,
        config.openaiCompatibleApiKey,
        route.modelId,
        options.prompt,
        temperature,
        options.systemPrompt,
        options.signal,
        config.openaiCompatibleAppendV1
      );
      break;
    case 'lm-studio':
      yield* streamOpenAICompatible(
        config.lmStudioBaseUrl || 'http://127.0.0.1:1234/v1',
        config.lmStudioApiKey || 'lm-studio',
        route.modelId,
        options.prompt,
        temperature,
        options.systemPrompt,
        options.signal
      );
      break;
    case 'claude-code':
      yield* streamClaudeCode(route.modelId, [{ role: 'user', content: options.prompt }], options.systemPrompt, options.signal);
      break;
  }
}

// ─── Chat (multi-turn) ───────────────────────────────────────────────

export async function* streamAIChat(
  config: AISettings,
  options: AIChatRequestOptions
): AsyncGenerator<string> {
  const route = resolveModel(options.model, config);
  const temperature = options.creativity ?? 0.7;

  switch (route.provider) {
    case 'openai':
      yield* streamOpenAIChat(config.openaiApiKey, route.modelId, options.messages, temperature, options.systemPrompt, options.signal);
      break;
    case 'anthropic':
      yield* streamAnthropicChat(config.anthropicApiKey, route.modelId, options.messages, temperature, options.systemPrompt, options.signal);
      break;
    case 'gemini':
      yield* streamGeminiChat(config.geminiApiKey, route.modelId, options.messages, temperature, options.systemPrompt, options.signal);
      break;
    case 'ollama':
      yield* streamOllamaChat(config.ollamaBaseUrl, route.modelId, options.messages, temperature, options.systemPrompt, options.signal);
      break;
    case 'openai-compatible':
      yield* streamOpenAICompatibleChat(
        config.openaiCompatibleBaseUrl,
        config.openaiCompatibleApiKey,
        route.modelId,
        options.messages,
        temperature,
        options.systemPrompt,
        options.signal,
        config.openaiCompatibleAppendV1
      );
      break;
    case 'lm-studio':
      yield* streamOpenAICompatibleChat(
        config.lmStudioBaseUrl || 'http://127.0.0.1:1234/v1',
        config.lmStudioApiKey || 'lm-studio',
        route.modelId,
        options.messages,
        temperature,
        options.systemPrompt,
        options.signal
      );
      break;
    case 'claude-code':
      yield* streamClaudeCode(route.modelId, options.messages, options.systemPrompt, options.signal);
      break;
  }
}

// ─── Claude Code CLI ─────────────────────────────────────────────────

// GUI apps don't inherit the shell PATH, so fall back to the usual install spots.
// ponytail: fixed list + PATH; add a settings override if users report odd installs.
export function findClaudeCodeBinary(): string | null {
  const home = os.homedir();
  const dirs = [
    ...(process.env.PATH || '').split(path.delimiter),
    path.join(home, '.local', 'bin'),
    path.join(home, '.claude', 'local'),
    '/opt/homebrew/bin',
    '/usr/local/bin',
  ];
  for (const dir of dirs) {
    if (!dir) continue;
    const candidate = path.join(dir, 'claude');
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

const CLAUDE_CODE_DEFAULT_SYSTEM_PROMPT = 'You are a helpful, concise assistant.';

// The CLI takes one prompt per run, so earlier turns are inlined as a transcript.
export function buildClaudeCodePrompt(messages: ChatMessage[]): string {
  if (messages.length <= 1) return messages[0]?.content ?? '';
  const history = messages
    .slice(0, -1)
    .map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content}`)
    .join('\n\n');
  const last = messages[messages.length - 1];
  return `Conversation so far:\n\n${history}\n\nReply to the user's latest message:\n\n${last.content}`;
}

/**
 * Runs `claude -p` in stream-json mode and yields text deltas. Auth comes from
 * the user's own `claude` login, so no API key is stored in SuperCmd. Tools,
 * MCP servers, slash commands, hooks and settings files are all disabled: this
 * is plain chat, not an agent. Temperature is not supported by the CLI.
 */
async function* streamClaudeCode(
  model: string,
  messages: ChatMessage[],
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const bin = findClaudeCodeBinary();
  if (!bin) {
    throw new Error('Claude Code is not installed. Install it from https://claude.com/claude-code and run `claude` then `/login`.');
  }

  const args = [
    '-p',
    '--output-format', 'stream-json',
    '--verbose',
    '--include-partial-messages',
    '--model', model,
    '--tools', '',
    '--setting-sources', '',
    '--strict-mcp-config',
    '--disable-slash-commands',
    '--no-session-persistence',
    '--system-prompt', systemPrompt || CLAUDE_CODE_DEFAULT_SYSTEM_PROMPT,
  ];

  const child = spawn(bin, args, { cwd: os.tmpdir(), stdio: ['pipe', 'pipe', 'pipe'] });
  const onAbort = () => child.kill('SIGTERM');
  signal?.addEventListener('abort', onAbort, { once: true });

  let stderr = '';
  let spawnError = null as Error | null;
  child.stderr.on('data', (chunk: Buffer) => { stderr += chunk.toString(); });
  const exited = new Promise<number | null>((resolve) => {
    child.on('error', (err) => { spawnError = err; resolve(null); });
    child.on('close', (code) => resolve(code));
  });

  // Prompt goes over stdin: no argv length limit, no flag parsing of user text.
  child.stdin.on('error', () => {});
  child.stdin.end(buildClaudeCodePrompt(messages));

  let failure: string | null = null;
  try {
    for await (const line of readline.createInterface({ input: child.stdout })) {
      let event: any;
      try {
        event = JSON.parse(line);
      } catch {
        continue;
      }
      if (event.type === 'stream_event' && event.event?.type === 'content_block_delta' && event.event.delta?.type === 'text_delta') {
        yield event.event.delta.text;
      } else if (event.type === 'result' && event.is_error) {
        failure = typeof event.result === 'string' && event.result.trim() ? event.result.trim() : 'Claude Code request failed.';
      }
    }
    const code = await exited;
    if (signal?.aborted) return;
    if (spawnError) throw spawnError;
    if (failure) throw new Error(failure);
    if (code) throw new Error(stderr.trim() || `Claude Code exited with code ${code}`);
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (child.exitCode === null) child.kill('SIGTERM');
  }
}

async function* streamOpenAIChat(
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const full: any[] = [];
  if (systemPrompt) full.push({ role: 'system', content: systemPrompt });
  for (const m of messages) full.push({ role: m.role, content: m.content });

  const payload: any = { model, messages: full, stream: true };
  if (!isOpenAIReasoningModel(model)) payload.temperature = temperature;
  const body = JSON.stringify(payload);

  const response = await httpRequest({
    hostname: 'api.openai.com',
    path: '/v1/chat/completions',
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
    body,
    signal,
    useHttps: true,
  });

  yield* parseSSE(response, (data) => {
    if (data === '[DONE]') return null;
    try {
      const parsed = JSON.parse(data);
      return parsed.choices?.[0]?.delta?.content || null;
    } catch {
      return null;
    }
  });
}

async function* streamOpenAICompatibleChat(
  baseUrl: string,
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal,
  appendV1?: boolean
): AsyncGenerator<string> {
  const full: any[] = [];
  if (systemPrompt) full.push({ role: 'system', content: systemPrompt });
  for (const m of messages) full.push({ role: m.role, content: m.content });

  const payload: any = { model, messages: full, stream: true };
  if (!isOpenAIReasoningModel(model)) payload.temperature = temperature;
  const body = JSON.stringify(payload);

  const normalizedBaseUrl = baseUrl.replace(/\/$/, '');
  const chatUrl = (appendV1 !== false && !normalizedBaseUrl.endsWith('/v1'))
    ? `${normalizedBaseUrl}/v1/chat/completions`
    : `${normalizedBaseUrl}/chat/completions`;
  const url = new URL(chatUrl);
  const useHttps = url.protocol === 'https:';

  const response = await httpRequest({
    hostname: url.hostname,
    port: url.port ? parseInt(url.port) : undefined,
    path: url.pathname,
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
    body,
    signal,
    useHttps,
  });

  yield* parseSSE(response, (data) => {
    if (data === '[DONE]') return null;
    try {
      const parsed = JSON.parse(data);
      return parsed.choices?.[0]?.delta?.content || null;
    } catch {
      return null;
    }
  });
}

async function* streamAnthropicChat(
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const body: any = {
    model,
    max_tokens: 4096,
    messages: messages.map((m) => ({ role: m.role, content: m.content })),
    stream: true,
  };
  if (temperature !== undefined && anthropicSupportsTemperature(model)) body.temperature = temperature;
  if (systemPrompt) body.system = systemPrompt;

  const response = await httpRequest({
    hostname: 'api.anthropic.com',
    path: '/v1/messages',
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': apiKey,
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify(body),
    signal,
    useHttps: true,
  });

  yield* parseSSE(response, (data) => {
    try {
      const parsed = JSON.parse(data);
      if (parsed.type === 'content_block_delta' && parsed.delta?.text) {
        return parsed.delta.text;
      }
      return null;
    } catch {
      return null;
    }
  });
}

async function* streamGeminiChat(
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const contents = messages.map((m) => ({
    role: m.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: m.content }],
  }));

  const body: any = { contents, generationConfig: { temperature } };
  if (systemPrompt) body.systemInstruction = { parts: [{ text: systemPrompt }] };

  const response = await httpRequest({
    hostname: 'generativelanguage.googleapis.com',
    path: `/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    useHttps: true,
  });

  yield* parseSSE(response, (data) => {
    try {
      const parsed = JSON.parse(data);
      const parts = parsed?.candidates?.[0]?.content?.parts;
      if (Array.isArray(parts)) {
        return parts.map((p: any) => (typeof p?.text === 'string' ? p.text : '')).join('') || null;
      }
      return null;
    } catch {
      return null;
    }
  });
}

async function* streamOllamaChat(
  baseUrl: string,
  model: string,
  messages: ChatMessage[],
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const url = new URL('/api/chat', baseUrl);
  const full: any[] = [];
  if (systemPrompt) full.push({ role: 'system', content: systemPrompt });
  for (const m of messages) full.push({ role: m.role, content: m.content });

  const body = {
    model,
    messages: full,
    stream: true,
    options: { temperature },
  };

  const useHttps = url.protocol === 'https:';
  const response = await httpRequest({
    hostname: url.hostname,
    port: url.port ? parseInt(url.port) : undefined,
    path: url.pathname,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    useHttps,
  });

  yield* parseNDJSON(response, (obj) => obj?.message?.content || null);
}

// ─── OpenAI ──────────────────────────────────────────────────────────

async function* streamOpenAI(
  apiKey: string,
  model: string,
  prompt: string,
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const messages: any[] = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  messages.push({ role: 'user', content: prompt });

  const payload: any = { model, messages, stream: true };
  if (!isOpenAIReasoningModel(model)) payload.temperature = temperature;
  const body = JSON.stringify(payload);

  const response = await httpRequest({
    hostname: 'api.openai.com',
    path: '/v1/chat/completions',
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`,
    },
    body,
    signal,
    useHttps: true,
  });

  yield* parseSSE(response, (data) => {
    if (data === '[DONE]') return null;
    try {
      const parsed = JSON.parse(data);
      return parsed.choices?.[0]?.delta?.content || null;
    } catch {
      return null;
    }
  });
}

// ─── OpenAI-Compatible (Generic) ──────────────────────────────────────

async function* streamOpenAICompatible(
  baseUrl: string,
  apiKey: string,
  model: string,
  prompt: string,
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal,
  appendV1?: boolean
): AsyncGenerator<string> {
  const messages: any[] = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  messages.push({ role: 'user', content: prompt });

  const payload: any = { model, messages, stream: true };
  if (!isOpenAIReasoningModel(model)) payload.temperature = temperature;
  const body = JSON.stringify(payload);

  const normalizedBaseUrl = baseUrl.replace(/\/$/, '');
  const chatUrl = (appendV1 !== false && !normalizedBaseUrl.endsWith('/v1'))
    ? `${normalizedBaseUrl}/v1/chat/completions`
    : `${normalizedBaseUrl}/chat/completions`;
  
  const url = new URL(chatUrl);
  const useHttps = url.protocol === 'https:';

  const response = await httpRequest({
    hostname: url.hostname,
    port: url.port ? parseInt(url.port) : undefined,
    path: url.pathname,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`,
    },
    body,
    signal,
    useHttps,
  });

  yield* parseSSE(response, (data) => {
    if (data === '[DONE]') return null;
    try {
      const parsed = JSON.parse(data);
      return parsed.choices?.[0]?.delta?.content || null;
    } catch {
      return null;
    }
  });
}

// ─── Anthropic ───────────────────────────────────────────────────────

async function* streamAnthropic(
  apiKey: string,
  model: string,
  prompt: string,
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const body: any = {
    model,
    max_tokens: 4096,
    messages: [{ role: 'user', content: prompt }],
    stream: true,
  };
  if (temperature !== undefined && anthropicSupportsTemperature(model)) body.temperature = temperature;
  if (systemPrompt) body.system = systemPrompt;

  const response = await httpRequest({
    hostname: 'api.anthropic.com',
    path: '/v1/messages',
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': apiKey,
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify(body),
    signal,
    useHttps: true,
  });

  yield* parseSSE(response, (data) => {
    try {
      const parsed = JSON.parse(data);
      if (parsed.type === 'content_block_delta' && parsed.delta?.text) {
        return parsed.delta.text;
      }
      return null;
    } catch {
      return null;
    }
  });
}

// ─── Gemini ──────────────────────────────────────────────────────────

async function* streamGemini(
  apiKey: string,
  model: string,
  prompt: string,
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const body: any = {
    contents: [{ role: 'user', parts: [{ text: prompt }] }],
    generationConfig: { temperature },
  };
  if (systemPrompt) {
    body.systemInstruction = { parts: [{ text: systemPrompt }] };
  }

  const response = await httpRequest({
    hostname: 'generativelanguage.googleapis.com',
    path: `/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    useHttps: true,
  });

  const parsed = JSON.parse(await readResponseBody(response) || '{}');
  const text = Array.isArray(parsed?.candidates?.[0]?.content?.parts)
    ? parsed.candidates[0].content.parts
        .map((part: any) => (typeof part?.text === 'string' ? part.text : ''))
        .join('')
    : '';

  if (text) {
    yield text;
    return;
  }

  const reason = String(parsed?.candidates?.[0]?.finishReason || parsed?.promptFeedback?.blockReason || '').trim();
  if (reason) throw new Error(`Gemini returned no text (${reason}).`);
  throw new Error('Gemini returned no text.');
}

// ─── Ollama ──────────────────────────────────────────────────────────

async function* streamOllama(
  baseUrl: string,
  model: string,
  prompt: string,
  temperature: number,
  systemPrompt?: string,
  signal?: AbortSignal
): AsyncGenerator<string> {
  const url = new URL('/api/generate', baseUrl);

  const body: any = {
    model,
    prompt,
    stream: true,
    options: { temperature },
  };
  if (systemPrompt) body.system = systemPrompt;

  const useHttps = url.protocol === 'https:';
  const response = await httpRequest({
    hostname: url.hostname,
    port: url.port ? parseInt(url.port) : undefined,
    path: url.pathname,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
    useHttps,
  });

  // Ollama uses NDJSON — each line is a JSON object
  yield* parseNDJSON(response, (obj) => {
    return obj.response || null;
  });
}

// ─── HTTP helpers ────────────────────────────────────────────────────

interface HttpRequestOptions {
  hostname: string;
  port?: number;
  path: string;
  method: string;
  headers: Record<string, string>;
  body: string;
  signal?: AbortSignal;
  useHttps: boolean;
}

function httpRequest(opts: HttpRequestOptions): Promise<http.IncomingMessage> {
  return new Promise((resolve, reject) => {
    const mod = opts.useHttps ? https : http;

    const reqOpts: https.RequestOptions = {
      hostname: opts.hostname,
      port: opts.port,
      path: opts.path,
      method: opts.method,
      headers: opts.headers,
    };

    const req = mod.request(reqOpts, (res) => {
      if (res.statusCode && res.statusCode >= 400) {
        let body = '';
        res.on('data', (chunk) => { body += chunk; });
        res.on('end', () => {
          reject(new Error(`HTTP ${res.statusCode}: ${body.slice(0, 500)}`));
        });
        return;
      }
      resolve(res);
    });

    req.on('error', reject);

    if (opts.signal) {
      if (opts.signal.aborted) {
        req.destroy();
        reject(new Error('Request aborted'));
        return;
      }
      opts.signal.addEventListener('abort', () => {
        req.destroy();
        reject(new Error('Request aborted'));
      }, { once: true });
    }

    req.write(opts.body);
    req.end();
  });
}

async function readResponseBody(response: http.IncomingMessage): Promise<string> {
  let body = '';
  for await (const rawChunk of response) {
    body += rawChunk.toString();
  }
  return body;
}

async function* parseSSE(
  response: http.IncomingMessage,
  extractChunk: (data: string) => string | null
): AsyncGenerator<string> {
  let buffer = '';

  for await (const rawChunk of response) {
    buffer += rawChunk.toString();

    const lines = buffer.split('\n');
    buffer = lines.pop() || ''; // keep incomplete line

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || !trimmed.startsWith('data: ')) continue;
      const data = trimmed.slice(6);
      const text = extractChunk(data);
      if (text) yield text;
    }
  }

  // Process remaining buffer
  if (buffer.trim()) {
    const trimmed = buffer.trim();
    if (trimmed.startsWith('data: ')) {
      const data = trimmed.slice(6);
      const text = extractChunk(data);
      if (text) yield text;
    }
  }
}

async function* parseNDJSON(
  response: http.IncomingMessage,
  extractChunk: (obj: any) => string | null
): AsyncGenerator<string> {
  let buffer = '';

  for await (const rawChunk of response) {
    buffer += rawChunk.toString();

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const obj = JSON.parse(trimmed);
        const text = extractChunk(obj);
        if (text) yield text;
      } catch {
        // skip malformed lines
      }
    }
  }

  if (buffer.trim()) {
    try {
      const obj = JSON.parse(buffer.trim());
      const text = extractChunk(obj);
      if (text) yield text;
    } catch {}
  }
}

// ─── Whisper Audio Transcription ─────────────────────────────────────

export interface TranscribeOptions {
  audioBuffer: Buffer;
  apiKey: string;
  model: string;
  language?: string;
  mimeType?: string;
  signal?: AbortSignal;
}

function resolveUploadMeta(mimeType?: string): { filename: string; contentType: string } {
  const normalized = String(mimeType || '').toLowerCase();
  if (normalized.includes('wav')) return { filename: 'audio.wav', contentType: 'audio/wav' };
  if (normalized.includes('mpeg') || normalized.includes('mp3')) return { filename: 'audio.mp3', contentType: 'audio/mpeg' };
  if (normalized.includes('mp4') || normalized.includes('m4a')) return { filename: 'audio.m4a', contentType: 'audio/mp4' };
  if (normalized.includes('ogg') || normalized.includes('oga')) return { filename: 'audio.ogg', contentType: 'audio/ogg' };
  if (normalized.includes('flac')) return { filename: 'audio.flac', contentType: 'audio/flac' };
  return { filename: 'audio.webm', contentType: 'audio/webm' };
}

export function transcribeAudio(opts: TranscribeOptions): Promise<string> {
  const boundary = `----SuperCmdBoundary${Date.now()}${Math.random().toString(36).slice(2)}`;
  const uploadMeta = resolveUploadMeta(opts.mimeType);

  const parts: Buffer[] = [];

  // file field
  parts.push(Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${uploadMeta.filename}"\r\nContent-Type: ${uploadMeta.contentType}\r\n\r\n`
  ));
  parts.push(opts.audioBuffer);
  parts.push(Buffer.from('\r\n'));

  // model field
  parts.push(Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n${opts.model}\r\n`
  ));

  // response_format field
  parts.push(Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\ntext\r\n`
  ));

  // language field (optional)
  if (opts.language) {
    parts.push(Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n${opts.language}\r\n`
    ));
  }

  parts.push(Buffer.from(`--${boundary}--\r\n`));

  const body = Buffer.concat(parts);

  return new Promise<string>((resolve, reject) => {
    const req = https.request(
      {
        hostname: 'api.openai.com',
        path: '/v1/audio/transcriptions',
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${opts.apiKey}`,
          'Content-Type': `multipart/form-data; boundary=${boundary}`,
          'Content-Length': body.length,
        },
      },
      (res) => {
        let responseBody = '';
        res.on('data', (chunk) => { responseBody += chunk; });
        res.on('end', () => {
          if (res.statusCode && res.statusCode >= 400) {
            reject(new Error(`Whisper API HTTP ${res.statusCode}: ${responseBody.slice(0, 500)}`));
            return;
          }
          resolve(responseBody.trim());
        });
      }
    );

    req.on('error', reject);

    if (opts.signal) {
      if (opts.signal.aborted) {
        req.destroy();
        reject(new Error('Transcription aborted'));
        return;
      }
      opts.signal.addEventListener('abort', () => {
        req.destroy();
        reject(new Error('Transcription aborted'));
      }, { once: true });
    }

    req.write(body);
    req.end();
  });
}
