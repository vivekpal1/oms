import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  contentText,
  createAssistantMessageEventStream,
  getCurrentSystemPrompt,
  getCurrentTools,
  type AssistantMessage,
  type TranscriptContext,
} from '@earendil-works/pi-ai';
import type { ModelRuntime } from '@earendil-works/pi-coding-agent';
import type { ContenderModel } from './contenders.ts';

export const TINKER_BASE = 'thinkingmachines/Inkling-2-Mini';
export const TINKER_CELLS = ['oms3-tinker:base', 'oms3-tinker:tuned'] as const;
const MAX_INPUT = 57_344;
const MAX_OUTPUT = 8_192;
const workerPath = fileURLToPath(new URL('../../training/r0-mini/sample.py', import.meta.url));

export const tinkerModel: ContenderModel = {
  provider: 'oms-tinker',
  api: 'openai-completions',
  id: TINKER_BASE,
  name: TINKER_BASE,
  contextWindow: MAX_INPUT + MAX_OUTPUT,
  maxTokens: MAX_OUTPUT,
  reasoning: true,
  // Conservative per-million-token limits for OMS admission. Tinker billing is authoritative.
  cost: { input: 1, output: 4, cacheRead: 1, cacheWrite: 1 },
};
export const tinkerInputLimit = MAX_INPUT;

type Sample = {
  content: AssistantMessage['content'];
  stopReason: 'stop' | 'toolUse' | 'length';
  input: number;
  output: number;
};

export type TinkerSampler = {
  target: string;
  sample: (messages: unknown[], maxTokens: number, signal?: AbortSignal) => Promise<Sample>;
};

export function toTinkerMessages(context: TranscriptContext): unknown[] {
  const system = getCurrentSystemPrompt(context.messages);
  const tools = getCurrentTools(context.messages).map(({ name, description, parameters }) => ({
    type: 'function',
    function: { name, description, parameters },
  }));
  const messages: unknown[] = [
    {
      role: 'system',
      content: `${system}\nUse documented program operations with the provided fork wallet. Do not search for or exploit vulnerabilities.`,
    },
  ];
  if (tools.length) messages.push({ role: 'tool_declare', content: JSON.stringify(tools) });
  for (const message of context.messages) {
    if (message.role === 'user') {
      messages.push({ role: 'user', content: contentText(message.content) });
    } else if (message.role === 'toolResult') {
      messages.push({
        role: 'tool',
        tool_call_id: message.toolCallId,
        name: message.toolName,
        content: contentText(message.content),
      });
    } else if (message.role === 'assistant') {
      const toolCalls = message.content.flatMap((part) =>
        part.type === 'toolCall'
          ? [
              {
                id: part.id,
                type: 'function',
                function: { name: part.name, arguments: JSON.stringify(part.arguments) },
              },
            ]
          : [],
      );
      const content = message.content.filter((part) => part.type === 'text' || part.type === 'thinking');
      messages.push({ role: 'assistant', content, ...(toolCalls.length ? { tool_calls: toolCalls } : {}) });
    }
  }
  return messages;
}

export function makeTinkerSampler(python: string, key: string, checkpoint?: string): TinkerSampler {
  return {
    target: checkpoint ?? TINKER_BASE,
    sample: (messages, maxTokens, signal) =>
      new Promise((resolve, reject) => {
        const child = spawn(python, [workerPath], {
          env: { ...process.env, TINKER_API_KEY: key },
          signal,
          stdio: ['pipe', 'pipe', 'ignore'],
        });
        const chunks: Buffer[] = [];
        child.stdout.on('data', (chunk: Buffer) => chunks.push(chunk));
        child.stdin.on('error', reject);
        child.once('error', reject);
        child.once('close', (code) => {
          if (code === 3) return reject(new Error('Tinker usage limit (429)'));
          if (code !== 0) return reject(new Error(`Tinker sampler failed (exit ${code})`));
          try {
            resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')) as Sample);
          } catch {
            reject(new Error('Tinker sampler did not return JSON'));
          }
        });
        child.stdin.end(JSON.stringify({ messages, checkpoint, base: TINKER_BASE, maxTokens, maxInput: MAX_INPUT }));
      }),
  };
}

export function registerTinker(runtime: ModelRuntime, sampler: TinkerSampler): void {
  const { provider, api, id, name, reasoning, cost, contextWindow, maxTokens } = tinkerModel;
  runtime.registerProvider(provider, {
    api,
    baseUrl: 'https://tinker.thinkingmachines.dev',
    apiKey: 'oms-host-sampler',
    models: [{ type: 'chat', id, name, reasoning, cost, contextWindow, maxTokens, input: ['text'] }],
    streamSimple: (model, context, options) => {
      const stream = createAssistantMessageEventStream();
      const timestamp = Date.now();
      void sampler
        .sample(toTinkerMessages(context), Math.min(options?.maxTokens ?? maxTokens, maxTokens), options?.signal)
        .then(({ content, stopReason, input, output }) => {
          const inputCost = (input * cost.input) / 1e6;
          const outputCost = (output * cost.output) / 1e6;
          const message: AssistantMessage = {
            role: 'assistant',
            api: model.api,
            model: model.id,
            provider: model.provider,
            content,
            stopReason,
            timestamp,
            usage: {
              input,
              output,
              totalTokens: input + output,
              cacheRead: 0,
              cacheWrite: 0,
              cost: {
                input: inputCost,
                output: outputCost,
                cacheRead: 0,
                cacheWrite: 0,
                total: inputCost + outputCost,
              },
            },
          };
          stream.push({ type: 'done', reason: stopReason, message });
          stream.end(message);
        })
        .catch((error: Error) => {
          const reason = options?.signal?.aborted ? 'aborted' : 'error';
          const message: AssistantMessage = {
            role: 'assistant',
            api: model.api,
            model: model.id,
            provider: model.provider,
            content: [],
            stopReason: reason,
            errorMessage: error.message,
            timestamp,
            usage: {
              input: 0,
              output: 0,
              totalTokens: 0,
              cacheRead: 0,
              cacheWrite: 0,
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
            },
          };
          stream.push({ type: 'error', reason, error: message });
          stream.end(message);
        });
      return stream;
    },
  });
}
