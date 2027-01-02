import { describe, expect, it, vi } from 'vitest'
import {
  createIpcTransport,
  IPC_STREAM_SILENCE_TIMEOUT_MS,
  type IpcStreamChunk,
  type IpcStreamStart,
} from '../src'

interface FakeSettings {
  provider: string
}

function setup(
  startImpl?: (request: IpcStreamStart<FakeSettings>) => void | Promise<unknown>,
  creditsErrorText?: () => string,
  networkErrorText?: () => string,
  overloadedErrorText?: () => string,
) {
  let listener: ((chunk: IpcStreamChunk) => void) | undefined
  const unsubscribe = vi.fn(() => {
    listener = undefined
  })
  const started: IpcStreamStart<FakeSettings>[] = []
  const cancelled: string[] = []
  const transport = createIpcTransport<FakeSettings>({
    onStream: (l) => {
      listener = l
      return unsubscribe
    },
    start: (request) => {
      started.push(request)
      return startImpl?.(request)
    },
    cancel: (requestId) => cancelled.push(requestId),
    getSettings: () => ({ provider: 'jianjingoffice' }),
    unknownErrorText: () => 'unknown error',
    timeoutErrorText: () => 'timed out',
    ...(creditsErrorText ? { creditsErrorText } : {}),
    ...(networkErrorText ? { networkErrorText } : {}),
    ...(overloadedErrorText ? { overloadedErrorText } : {}),
  })
  const cb = {
    onDelta: vi.fn(),
    onReasoning: vi.fn(),
    onToolCall: vi.fn(),
    onStopReason: vi.fn(),
    onUsage: vi.fn(),
    onDone: vi.fn(),
    onError: vi.fn(),
  }
  const handle = transport.stream({ system: 'sys', messages: [], tools: [] }, cb)
  // overloaded retries start a new attempt with a fresh requestId; default to the latest
  const emit = (chunk: Omit<IpcStreamChunk, 'requestId'> & { requestId?: string }) =>
    listener?.({ requestId: started[started.length - 1]!.requestId, ...chunk })
  return { started, cancelled, cb, handle, emit, unsubscribe }
}

describe('createIpcTransport', () => {
  it('starts one request with settings and forwards deltas and tool calls', () => {
    const { started, cb, emit } = setup()
    expect(started).toHaveLength(1)
    expect(started[0]!.settings).toEqual({ provider: 'jianjingoffice' })
    expect(started[0]!.system).toBe('sys')

    emit({ type: 'delta', text: 'hi' })
    emit({ type: 'delta' })
    emit({ type: 'tool-call', toolCall: { id: 'c1', name: 'read', input: {} } })
    expect(cb.onDelta).toHaveBeenNthCalledWith(1, 'hi')
    expect(cb.onDelta).toHaveBeenNthCalledWith(2, '')
    expect(cb.onToolCall).toHaveBeenCalledWith({ id: 'c1', name: 'read', input: {} })
  })

  it('forwards reasoning chunks separately from text deltas', () => {
    const { cb, emit } = setup()
    emit({ type: 'reasoning', text: 'thinking…' })
    emit({ type: 'reasoning' }) // payload-less chunk carries nothing
    expect(cb.onReasoning).toHaveBeenCalledTimes(1)
    expect(cb.onReasoning).toHaveBeenCalledWith('thinking…')
    expect(cb.onDelta).not.toHaveBeenCalled()
  })

  it('ignores chunks for other requestIds', () => {
    const { cb, emit } = setup()
    emit({ requestId: 'someone-else', type: 'delta', text: 'nope' })
    expect(cb.onDelta).not.toHaveBeenCalled()
  })

  it('unsubscribes on done', () => {
    const { cb, emit, unsubscribe } = setup()
    emit({ type: 'done' })
    expect(cb.onDone).toHaveBeenCalledTimes(1)
    expect(cb.onStopReason).not.toHaveBeenCalled()
    expect(unsubscribe).toHaveBeenCalledTimes(1)
  })

  it('forwards a stopReason carried on the done chunk before onDone', () => {
    const { cb, emit } = setup()
    emit({ type: 'done', stopReason: 'max_tokens' })
    expect(cb.onStopReason).toHaveBeenCalledWith('max_tokens')
    expect(cb.onDone).toHaveBeenCalledTimes(1)
  })

  it('maps error chunks to onError with the localized fallback', () => {
    const { cb, emit, unsubscribe } = setup()
    emit({ type: 'error' })
    expect(cb.onError).toHaveBeenCalledWith('unknown error')
    expect(unsubscribe).toHaveBeenCalledTimes(1)
  })

  it('ignores an unknown future chunk type instead of failing the run', () => {
    const { cb, emit, unsubscribe } = setup()
    emit({ type: 'progress' } as never)
    expect(cb.onError).not.toHaveBeenCalled()
    expect(cb.onDone).not.toHaveBeenCalled()
    expect(unsubscribe).not.toHaveBeenCalled()
    // the run survived rather than merely going quiet
    emit({ type: 'done' })
    expect(cb.onDone).toHaveBeenCalledTimes(1)
  })

  it('cancel forwards the requestId to the bridge', () => {
    const { started, cancelled, handle } = setup()
    handle.cancel()
    expect(cancelled).toEqual([started[0]!.requestId])
  })

  it('maps a timeout error code to the localized timeout message', () => {
    const { cb, emit } = setup()
    emit({ type: 'error', error: 'AI request timed out: no data received', errorCode: 'timeout' })
    expect(cb.onError).toHaveBeenCalledWith('timed out')
  })

  it('maps a credits error code to the localized credits message', () => {
    const { cb, emit } = setup(undefined, () => 'credits used up')
    emit({
      type: 'error',
      error: 'Your JianjingOffice credits have been exhausted.',
      errorCode: 'credits',
    })
    expect(cb.onError).toHaveBeenCalledWith('credits used up')
  })

  it('maps a network error code to the localized network message', () => {
    const { cb, emit } = setup(undefined, undefined, () => 'network problem')
    emit({
      type: 'error',
      error: 'Claude fetch failed: fetch failed cause=ECONNRESET',
      errorCode: 'network',
    })
    expect(cb.onError).toHaveBeenCalledWith('network problem')
  })

  it('a network error code without networkErrorText falls back to the carried text', () => {
    const { cb, emit } = setup()
    emit({
      type: 'error',
      error: 'Claude fetch failed: fetch failed cause=ECONNRESET',
      errorCode: 'network',
    })
    expect(cb.onError).toHaveBeenCalledWith('Claude fetch failed: fetch failed cause=ECONNRESET')
  })

  it('a credits error code without creditsErrorText falls back to the carried text', () => {
    const { cb, emit } = setup()
    emit({
      type: 'error',
      error: 'Your JianjingOffice credits have been exhausted.',
      errorCode: 'credits',
    })
    expect(cb.onError).toHaveBeenCalledWith('Your JianjingOffice credits have been exhausted.')
  })

  it('retries an overloaded gateway quietly, then maps it to the localized busy message', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit, started } = setup(undefined, undefined, undefined, () => 'service busy')
      const overloaded = () => ({
        type: 'error' as const,
        error: 'HTTP 429: engine overloaded',
        errorCode: 'overloaded' as const,
      })
      emit(overloaded()) // attempt 1 → quiet retry in 1.5s
      expect(cb.onError).not.toHaveBeenCalled()
      vi.advanceTimersByTime(1_500)
      expect(started).toHaveLength(2)
      emit(overloaded()) // attempt 2 → quiet retry in 4s
      vi.advanceTimersByTime(4_000)
      expect(started).toHaveLength(3)
      emit(overloaded()) // attempt 3 → give up
      expect(cb.onError).toHaveBeenCalledTimes(1)
      expect(cb.onError).toHaveBeenCalledWith('service busy')
    } finally {
      vi.useRealTimers()
    }
  })

  it('an overloaded retry that succeeds runs to done without surfacing an error', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit } = setup()
      emit({ type: 'error', error: 'HTTP 503: overloaded', errorCode: 'overloaded' })
      vi.advanceTimersByTime(1_500)
      emit({ type: 'delta', text: 'ok' })
      emit({ type: 'done' })
      expect(cb.onError).not.toHaveBeenCalled()
      expect(cb.onDelta).toHaveBeenCalledWith('ok')
      expect(cb.onDone).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not retry an overload once output already reached the UI', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit, started } = setup(undefined, undefined, undefined, () => 'service busy')
      emit({ type: 'delta', text: 'partial' })
      emit({ type: 'error', error: 'HTTP 429: engine overloaded', errorCode: 'overloaded' })
      vi.advanceTimersByTime(10_000)
      expect(started).toHaveLength(1)
      expect(cb.onError).toHaveBeenCalledWith('service busy')
    } finally {
      vi.useRealTimers()
    }
  })

  it('an overloaded error without overloadedErrorText falls back to the carried text after retries', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit } = setup()
      const overloaded = () => ({
        type: 'error' as const,
        error: 'HTTP 429: engine overloaded',
        errorCode: 'overloaded' as const,
      })
      emit(overloaded())
      vi.advanceTimersByTime(1_500)
      emit(overloaded())
      vi.advanceTimersByTime(4_000)
      emit(overloaded())
      expect(cb.onError).toHaveBeenCalledWith('HTTP 429: engine overloaded')
    } finally {
      vi.useRealTimers()
    }
  })

  it('fails the run after prolonged silence; pings re-arm the watchdog', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit, started, cancelled } = setup()
      emit({ type: 'delta', text: 'x' })
      vi.advanceTimersByTime(IPC_STREAM_SILENCE_TIMEOUT_MS - 1)
      emit({ type: 'ping' })
      vi.advanceTimersByTime(IPC_STREAM_SILENCE_TIMEOUT_MS - 1)
      expect(cb.onError).not.toHaveBeenCalled()
      vi.advanceTimersByTime(IPC_STREAM_SILENCE_TIMEOUT_MS)
      expect(cb.onError).toHaveBeenCalledWith('timed out')
      expect(cancelled).toEqual([started[0]!.requestId])
    } finally {
      vi.useRealTimers()
    }
  })

  it('done disarms the silence watchdog', () => {
    vi.useFakeTimers()
    try {
      const { cb, emit } = setup()
      emit({ type: 'done' })
      vi.advanceTimersByTime(IPC_STREAM_SILENCE_TIMEOUT_MS * 2)
      expect(cb.onError).not.toHaveBeenCalled()
      expect(cb.onDone).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a rejected start fails the run instead of leaving it pending', async () => {
    const { cb } = setup(() => Promise.reject(new Error('no handler registered')))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(cb.onError).toHaveBeenCalledWith('no handler registered')
    expect(cb.onDone).not.toHaveBeenCalled()
  })
})

describe('createIpcTransport usage', () => {
  it('forwards a usage chunk to onUsage before done', () => {
    const { cb, emit } = setup()
    emit({ type: 'usage', usage: { inputTokens: 12, outputTokens: 3 } })
    emit({ type: 'done' })
    expect(cb.onUsage).toHaveBeenCalledWith({ inputTokens: 12, outputTokens: 3 })
    expect(cb.onUsage).toHaveBeenCalledTimes(1)
    expect(cb.onDone).toHaveBeenCalledTimes(1)
  })

  it('ignores a usage chunk with no payload', () => {
    const { cb, emit } = setup()
    emit({ type: 'usage' })
    expect(cb.onUsage).not.toHaveBeenCalled()
  })
})
