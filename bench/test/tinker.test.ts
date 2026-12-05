import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { ModelRuntime } from '@earendil-works/pi-coding-agent';
import { normalizeContext } from '@earendil-works/pi-ai';
import { registerTinker, tinkerModel, toTinkerMessages } from '../src/tinker.ts';

test('Tinker sees the current OMS tool declaration and preserves tool call/result pairing', () => {
  const { api, id, provider } = tinkerModel;
  const context = normalizeContext({
    systemPrompt: 'Run the benchmark.',
    tools: [{ name: 'read', description: 'Read a file', parameters: { type: 'object' } }],
    messages: [
      { role: 'user', content: 'Read GOAL.md', timestamp: 1 },
      {
        role: 'assistant',
        api,
        provider,
        model: id,
        timestamp: 2,
        stopReason: 'toolUse',
        usage: {
          input: 1,
          output: 1,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 2,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        content: [{ type: 'toolCall', id: 'call_1', name: 'read', arguments: { path: 'GOAL.md' } }],
      },
      {
        role: 'toolResult',
        toolName: 'read',
        toolCallId: 'call_1',
        timestamp: 3,
        content: [{ type: 'text', text: 'goal' }],
        isError: false,
      },
    ],
  });
  const result = toTinkerMessages(context);
  assert.deepEqual(result.slice(1), [
    {
      role: 'tool_declare',
      content:
        '[{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object"}}}]',
    },
    { role: 'user', content: 'Read GOAL.md' },
    {
      role: 'assistant',
      content: [],
      tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'read', arguments: '{"path":"GOAL.md"}' } }],
    },
    { role: 'tool', tool_call_id: 'call_1', name: 'read', content: 'goal' },
  ]);
});

test('registered Tinker cell dispatches through the sampler without provider network', async (t) => {
  const scratch = mkdtempSync(join(tmpdir(), 'oms-tinker-test-'));
  t.after(() => rmSync(scratch, { recursive: true, force: true }));
  const runtime = await ModelRuntime.create({
    authPath: join(scratch, 'auth.json'),
    modelsPath: null,
    allowModelNetwork: false,
    refreshOnCreate: false,
  });
  const { provider, id, maxTokens } = tinkerModel;
  const tool = { type: 'toolCall' as const, id: 'call_mock', name: 'read', arguments: { path: 'GOAL.md' } };
  registerTinker(runtime, {
    target: 'tinker://fake/sampler_weights/final',
    sample: async (messages, limit) => {
      assert.equal(limit, maxTokens);
      assert.deepEqual(messages.at(-1), { role: 'user', content: 'Read GOAL.md' });
      return { content: [tool], stopReason: 'toolUse', input: 100, output: 10 };
    },
  });
  const model = runtime.getModel(provider, id);
  assert.ok(model);
  const result = await runtime
    .streamSimple(model, {
      messages: [{ role: 'user', content: 'Read GOAL.md', timestamp: 1 }],
    })
    .result();
  assert.equal(result.stopReason, 'toolUse');
  assert.deepEqual(result.content, [tool]);
  assert.equal(result.usage.totalTokens, 110);
});
