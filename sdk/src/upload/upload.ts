import { MAX_UPLOAD_BYTES, UPLOAD_TARGETS } from '../constants';
import { encodePathSegment } from '../http/base-url';
import type { HttpTransport } from '../http/transport';
import { FakeDreamValidationError } from '../errors';
import { isBlob } from '../util/type-guards';
import type { UploadInput, UploadResult } from '../types/workspaces';

export function bodyByteLength(body: UploadInput['body']): number {
  if (isBlob(body)) return body.size;
  if (typeof body === 'string') return new TextEncoder().encode(body).byteLength;
  if (body instanceof ArrayBuffer) return body.byteLength;
  if (ArrayBuffer.isView(body)) return body.byteLength;
  throw new FakeDreamValidationError('upload body must be a Blob, ArrayBuffer, view or string', 'body');
}

export function uploadFile(
  http: HttpTransport,
  workspace: string,
  input: UploadInput,
): Promise<UploadResult> {
  if (!UPLOAD_TARGETS.includes(input.target)) {
    throw new FakeDreamValidationError(
      `target must be one of ${UPLOAD_TARGETS.join(', ')}`,
      'target',
    );
  }
  if (typeof input.name !== 'string' || input.name.trim().length === 0) {
    throw new FakeDreamValidationError('upload name must not be empty', 'name');
  }
  if (input.body === undefined || input.body === null) {
    throw new FakeDreamValidationError('upload body must not be empty', 'body');
  }
  const bytes = bodyByteLength(input.body);
  if (bytes === 0) {
    throw new FakeDreamValidationError('upload body must not be empty', 'body');
  }
  if (bytes > MAX_UPLOAD_BYTES) {
    throw new FakeDreamValidationError(
      `upload body must be at most ${MAX_UPLOAD_BYTES} bytes`,
      'body',
    );
  }
  return http.request<UploadResult>(
    'POST',
    `/v1/workspaces/${encodePathSegment(workspace)}/files`,
    {
      query: {
        target: input.target,
        name: input.name,
        overwrite: input.overwrite,
      },
      body: input.body as BodyInit,
      contentType: 'application/octet-stream',
    },
  );
}
