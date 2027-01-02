import { afterEach, describe, expect, it, vi } from 'vitest'
import type { AgentToolCall } from '@jianjingoffice/agent-core'
import { streamOpenAiCompatible } from '../src/protocols/openai-compatible'
import { streamAnthropic } from '../src/protocols/anthropic'
import { ChatChunkJsonFilter, extractChatChunk } from '../src/protocols/shared'
import { okResponse, sseStream } from './test-utils'

/** Collect filter output into display text + recovered tool calls. */
function drain(frames: Array<{ text?: string; toolCalls?: AgentToolCall[] }>) {
  let text = ''
  const toolCalls: AgentToolCall[] = []
  for (const frame of frames) {
    if (frame.text) text += frame.text
    toolCalls.push(...(frame.toolCalls ?? []))
  }
  return { text, toolCalls }
}

const FLATTENED_FRAME =
  '{"index":0,"finish_reason":"tool_calls","delta":{"role":"assistant","content":null,' +
  '"reasoning_content":null,"reasoning":null,"encrypted_content":null,"audio":null,' +
  '"tool_calls":[{"id":"call_2027010220552890d07ca7a41a4eca_0","index":0,"type":"function",' +
  '"function":{"name":"apply_ops","arguments":"{\\"ops\\":[{\\"op\\":\\"setParagraphFormat\\",' +
  '\\"target\\":{\\"blockIndexes\\":[0,1]} ,\\"align\\":\\"center\\"}]}"}}]}}'

describe('extractChatChunk', () => {
  it('recognizes a flattened chunk frame and extracts its tool call', () => {
    const recovered = extractChatChunk(JSON.parse(FLATTENED_FRAME))
    expect(recovered).toBeDefined()
    expect(recovered?.text).toBeUndefined()
    expect(recovered?.toolCalls).toHaveLength(1)
    expect(recovered?.toolCalls?.[0].name).toBe('apply_ops')
    expect(recovered?.toolCalls?.[0].input).toEqual({
      ops: [{ op: 'setParagraphFormat', target: { blockIndexes: [0, 1] }, align: 'center' }],
    })
  })

  it('recognizes the standard choices[0].delta shape', () => {
    const chunk = {
      id: 'chatcmpl-1',
      object: 'chat.completion.chunk',
      choices: [{ index: 0, delta: { content: 'hello' }, finish_reason: null }],
    }
    const recovered = extractChatChunk(chunk)
    expect(recovered?.text).toBe('hello')
    expect(recovered?.toolCalls).toBeUndefined()
  })

  it('rejects ordinary JSON a model might print', () => {
    expect(extractChatChunk({ foo: { content: 'x' } })).toBeUndefined()
    expect(extractChatChunk({ choices: 'no' })).toBeUndefined()
    expect(extractChatChunk({ delta: 'plain string' })).toBeUndefined()
    expect(extractChatChunk([1, 2, 3])).toBeUndefined()
  })
})

describe('ChatChunkJsonFilter', () => {
  it('converts a flattened frame into a tool call instead of display text', () => {
    const filter = new ChatChunkJsonFilter()
    const { text, toolCalls } = drain(filter.push(`${FLATTENED_FRAME}\n`))
    expect(text).toBe('')
    expect(toolCalls).toHaveLength(1)
    expect(toolCalls[0].name).toBe('apply_ops')
    expect(drain(filter.flush()).text).toBe('')
  })

  it('reassembles a chunk frame delivered across fragments', () => {
    const filter = new ChatChunkJsonFilter()
    const split = FLATTENED_FRAME.split('"finish_reason"')
    const first = drain(filter.push(`${split[0]}"finish_reason"`))
    expect(first.text).toBe('')
    expect(first.toolCalls).toHaveLength(0)
    const rest = drain(filter.push(`${split.slice(1).join('"finish_reason"')}\n`))
    expect(rest.text).toBe('')
    expect(rest.toolCalls).toHaveLength(1)
  })

  it('passes ordinary prose through immediately, newlines intact', () => {
    const filter = new ChatChunkJsonFilter()
    expect(drain(filter.push('好的，我来帮你')).text).toBe('好的，我来帮你')
    expect(drain(filter.push('润色这段文字。\n第二段')).text).toBe('润色这段文字。\n第二段')
    expect(filter.flush()).toEqual([])
  })

  it('passes model-written JSON that is not a chunk frame through as text', () => {
    const filter = new ChatChunkJsonFilter()
    const line = '{"example":"not a chunk"}\n'
    const out = drain(filter.push(line))
    expect(out.text).toBe(line)
    expect(out.toolCalls).toHaveLength(0)
    // pretty-printed JSON spanning lines is never swallowed
    const pretty = '{\n  "a": 1\n}\n'
    expect(drain(filter.push(pretty)).text).toBe(pretty)
  })

  it('handles a chunk frame followed by prose on the next line', () => {
    const filter = new ChatChunkJsonFilter()
    const out = drain(filter.push(`${FLATTENED_FRAME}\n这是说明文字`))
    expect(out.toolCalls).toHaveLength(1)
    expect(out.text).toBe('这是说明文字')
  })

  it('flushes an incomplete candidate line as text at stream end', () => {
    const filter = new ChatChunkJsonFilter()
    // held while it could still be a chunk frame arriving in fragments
    const pushed = drain(filter.push('{"delta":{"content":"partial'))
    expect(pushed.text).toBe('')
    expect(pushed.toolCalls).toHaveLength(0)
    const flushed = drain(filter.flush())
    expect(flushed.text).toBe('{"delta":{"content":"partial')
    expect(flushed.toolCalls).toHaveLength(0)
  })
})

describe('gateway text-flattened streams (end to end)', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  function collector() {
    let text = ''
    const toolCalls: AgentToolCall[] = []
    return {
      get text() {
        return text
      },
      toolCalls,
      get cb() {
        return {
          signal: new AbortController().signal,
          onDelta: (t: string) => {
            text += t
          },
          onToolCall: (call: AgentToolCall) => toolCalls.push(call),
        }
      },
    }
  }

  it('openai-compatible: a content delta carrying the flattened frame runs the tool', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          okResponse(
            sseStream([
              `data: {"choices":[{"delta":{"content":${JSON.stringify(FLATTENED_FRAME)}},"finish_reason":null}]}`,
              'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
              'data: [DONE]',
            ]),
          ),
        ),
    )
    const run = collector()
    await streamOpenAiCompatible(
      'https://gw.example/v1',
      { apiKey: 'k', model: 'm' },
      'sys',
      [],
      [],
      100,
      run.cb,
    )
    expect(run.text).not.toContain('"tool_calls"')
    expect(run.text).not.toContain('finish_reason')
    expect(run.toolCalls).toHaveLength(1)
    expect(run.toolCalls[0].name).toBe('apply_ops')
  })

  it('anthropic: a text_delta carrying the flattened frame runs the tool', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          okResponse(
            sseStream([
              'data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}',
              `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":${JSON.stringify(FLATTENED_FRAME)}}}`,
              'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}',
            ]),
          ),
        ),
    )
    const run = collector()
    await streamAnthropic(
      { apiKey: 'k', model: 'm' },
      'sys',
      [],
      [],
      100,
      run.cb,
      'https://api.anthropic.com',
    )
    expect(run.text).not.toContain('finish_reason')
    expect(run.toolCalls).toHaveLength(1)
    expect(run.toolCalls[0].name).toBe('apply_ops')
  })
})
