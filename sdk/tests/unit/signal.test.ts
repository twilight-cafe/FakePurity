import { afterEach, describe, expect, it, vi } from 'vitest';
import { linkSignals } from '../../src/http/signal';
import { FakeDreamTimeoutError } from '../../src/errors';
import { abortReason } from '../../src/util/type-guards';

afterEach(() => {
  vi.useRealTimers();
});

describe('linkSignals', () => {
  it('does not time out when the timeout is disabled', () => {
    const linked = linkSignals(undefined, 0);
    expect(linked.signal.aborted).toBe(false);
    expect(linked.timedOut()).toBe(false);
    linked.cleanup();
  });

  it('times out and exposes the timeout error as the reason', () => {
    vi.useFakeTimers();
    const linked = linkSignals(undefined, 1000);
    expect(linked.signal.aborted).toBe(false);
    vi.advanceTimersByTime(999);
    expect(linked.signal.aborted).toBe(false);
    vi.advanceTimersByTime(1);
    expect(linked.timedOut()).toBe(true);
    expect(linked.signal.aborted).toBe(true);
    expect(linked.signal.reason).toBeInstanceOf(FakeDreamTimeoutError);
    expect((linked.signal.reason as FakeDreamTimeoutError).timeoutMs).toBe(1000);
    linked.cleanup();
  });

  it('forwards an external abort reason', () => {
    const controller = new AbortController();
    const linked = linkSignals(controller.signal, 0);
    const reason = new Error('stop now');
    controller.abort(reason);
    expect(linked.signal.aborted).toBe(true);
    expect(linked.signal.reason).toBe(reason);
    expect(linked.timedOut()).toBe(false);
    linked.cleanup();
  });

  it('handles an already aborted external signal', () => {
    const controller = new AbortController();
    const reason = new Error('already');
    controller.abort(reason);
    const linked = linkSignals(controller.signal, 5000);
    expect(linked.signal.aborted).toBe(true);
    expect(linked.signal.reason).toBe(reason);
    expect(linked.timedOut()).toBe(false);
    linked.cleanup();
  });

  it('does not schedule a timeout for an already aborted signal', () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    controller.abort(new Error('already'));
    const linked = linkSignals(controller.signal, 1000);
    vi.advanceTimersByTime(5000);
    expect(linked.timedOut()).toBe(false);
    linked.cleanup();
  });

  it('cancels the timeout when the external signal aborts', () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const linked = linkSignals(controller.signal, 1000);
    controller.abort(new Error('manual'));
    vi.advanceTimersByTime(5000);
    expect(linked.timedOut()).toBe(false);
    expect(linked.signal.aborted).toBe(true);
    linked.cleanup();
  });

  it('clears the timer on cleanup', () => {
    vi.useFakeTimers();
    const linked = linkSignals(undefined, 500);
    linked.cleanup();
    vi.advanceTimersByTime(5000);
    expect(linked.signal.aborted).toBe(false);
    expect(linked.timedOut()).toBe(false);
  });

  it('removes the external abort listener on cleanup', () => {
    const controller = new AbortController();
    const linked = linkSignals(controller.signal, 0);
    linked.cleanup();
    controller.abort(new Error('late'));
    expect(linked.signal.aborted).toBe(false);
  });

  it('can be cleaned up even when no timer was created', () => {
    const linked = linkSignals(undefined, 0);
    expect(() => linked.cleanup()).not.toThrow();
    expect(() => linked.cleanup()).not.toThrow();
  });
});

describe('abortReason', () => {
  it('returns the signal reason when present', () => {
    const controller = new AbortController();
    const reason = new Error('reason');
    controller.abort(reason);
    expect(abortReason(controller.signal)).toBe(reason);
  });

  it('creates a standard AbortError when no reason exists', () => {
    const fake = { reason: undefined } as unknown as AbortSignal;
    const error = abortReason(fake) as Error;
    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('AbortError');
    expect(error.message).toBe('This operation was aborted');
  });
});
