import { FakeDreamTimeoutError } from '../errors';

export interface LinkedSignal {
  signal: AbortSignal;
  cleanup(): void;
  timedOut(): boolean;
}

export function linkSignals(external: AbortSignal | undefined, timeoutMs: number): LinkedSignal {
  const controller = new AbortController();
  let timeoutTriggered = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const forwardAbort = () => {
    if (timer !== undefined) clearTimeout(timer);
    controller.abort(external?.reason);
  };
  if (external !== undefined) {
    if (external.aborted) {
      controller.abort(external.reason);
    } else {
      external.addEventListener('abort', forwardAbort, { once: true });
    }
  }
  if (timeoutMs > 0 && !controller.signal.aborted) {
    timer = setTimeout(() => {
      timeoutTriggered = true;
      controller.abort(new FakeDreamTimeoutError(timeoutMs));
    }, timeoutMs);
  }
  return {
    signal: controller.signal,
    cleanup() {
      if (timer !== undefined) clearTimeout(timer);
      external?.removeEventListener('abort', forwardAbort);
    },
    timedOut() {
      return timeoutTriggered;
    },
  };
}
