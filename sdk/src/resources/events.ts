import type { HttpTransport } from '../http/transport';
import { readNdjson } from '../events/ndjson';
import type {
  EventIterateOptions,
  EventSubscribeOptions,
  EventSubscription,
  FakeDreamEvent,
} from '../types/events';
import { abortReason } from '../util/type-guards';

export class EventsResource {
  constructor(private readonly http: HttpTransport) {}

  subscribe(options: EventSubscribeOptions = {}): EventSubscription {
    const controller = new AbortController();
    let closed = false;
    let removeExternalListener = () => {};
    let resolveDone!: () => void;
    const done = new Promise<void>((resolve) => {
      resolveDone = resolve;
    });
    const close = () => {
      if (closed) return;
      closed = true;
      removeExternalListener();
      controller.abort();
      try {
        options.onClose?.();
      } catch {
        // A consumer callback must not break the subscription lifecycle.
      }
      resolveDone();
    };
    if (options.signal !== undefined) {
      if (options.signal.aborted) {
        close();
      } else {
        const onAbort = () => close();
        options.signal.addEventListener('abort', onAbort, { once: true });
        removeExternalListener = () => options.signal?.removeEventListener('abort', onAbort);
      }
    }
    if (!closed) {
      void (async () => {
        try {
          const response = await this.http.stream('/v1/events', {
            signal: controller.signal,
            headers: options.headers,
          });
          for await (const event of readNdjson(response)) {
            if (closed) break;
            options.onEvent?.(event);
          }
        } catch (error) {
          if (!closed) {
            try {
              options.onError?.(error);
            } catch {
              // A consumer callback must not break the subscription lifecycle.
            }
          }
        } finally {
          close();
        }
      })();
    }
    return {
      get closed() {
        return closed;
      },
      done,
      close,
    };
  }

  async *iterate(options: EventIterateOptions = {}): AsyncGenerator<FakeDreamEvent> {
    const controller = new AbortController();
    const external = options.signal;
    const onAbort = () => controller.abort(external?.reason);
    if (external !== undefined) {
      if (external.aborted) throw abortReason(external);
      external.addEventListener('abort', onAbort, { once: true });
    }
    try {
      const response = await this.http.stream('/v1/events', {
        signal: controller.signal,
        headers: options.headers,
      });
      yield* readNdjson(response);
    } finally {
      external?.removeEventListener('abort', onAbort);
      controller.abort();
    }
  }
}
