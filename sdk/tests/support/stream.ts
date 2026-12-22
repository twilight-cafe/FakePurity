const encoder = new TextEncoder();

export function ndjsonResponse(chunks: string[], status = 200): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, {
    status,
    headers: { 'content-type': 'application/x-ndjson; charset=utf-8' },
  });
}

export interface ControlledResponse {
  response: Response;
  push(text: string): void;
  close(): void;
  fail(error: unknown): void;
}

export function controlledResponse(): ControlledResponse {
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined;
  const body = new ReadableStream<Uint8Array>({
    start(value) {
      controller = value;
    },
  });
  return {
    response: new Response(body, {
      status: 200,
      headers: { 'content-type': 'application/x-ndjson' },
    }),
    push(text) {
      controller?.enqueue(encoder.encode(text));
    },
    close() {
      controller?.close();
    },
    fail(error) {
      controller?.error(error);
    },
  };
}
