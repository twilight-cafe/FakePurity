import { describe, expect, it } from 'vitest';
import { MAX_UPLOAD_BYTES } from '../../src/constants';
import { FakeDreamValidationError } from '../../src/errors';
import { bodyByteLength, uploadFile } from '../../src/upload/upload';
import { HttpTransport } from '../../src/http/transport';
import type { UploadInput } from '../../src/types/workspaces';
import { FetchMock, jsonOk } from '../support/fetch-mock';

function transportWith(mock: FetchMock): HttpTransport {
  return new HttpTransport({ fetch: mock.fetch });
}

function uploadInput(overrides: Partial<UploadInput> = {}): UploadInput {
  return {
    target: 'data',
    name: 'prices.csv',
    body: 'a,b\n1,2\n',
    ...overrides,
  };
}

describe('bodyByteLength', () => {
  it('measures a Blob by its size', () => {
    expect(bodyByteLength(new Blob(['abcdef']))).toBe(6);
    expect('abcdef'.length).toBe(6);
  });

  it('measures a Blob with unicode content by its UTF-8 size', () => {
    expect(bodyByteLength(new Blob(['数据']))).toBe(6);
    expect(new Blob(['数据']).size).toBe(6);
  });

  it('measures a string by its UTF-8 size', () => {
    expect(bodyByteLength('abc')).toBe(3);
    expect('abc'.length).toBe(3);
  });

  it('measures a multi-byte string correctly', () => {
    expect(bodyByteLength('数据')).toBe(6);
    expect('数据'.length).toBe(2);
  });

  it('measures an ArrayBuffer by its byte length', () => {
    expect(bodyByteLength(new ArrayBuffer(9))).toBe(9);
  });

  it('measures a typed array view by its byte length', () => {
    expect(bodyByteLength(new Uint8Array([1, 2, 3, 4]))).toBe(4);
  });

  it('measures a sub-view by the view length, not the backing buffer', () => {
    const buffer = new ArrayBuffer(16);
    const view = new Uint8Array(buffer, 4, 6);
    expect(bodyByteLength(view)).toBe(6);
  });

  it('measures a DataView', () => {
    expect(bodyByteLength(new DataView(new ArrayBuffer(7)))).toBe(7);
  });

  it('rejects an unsupported body at runtime', () => {
    const body = { nope: true } as unknown as UploadInput['body'];
    expect(() => bodyByteLength(body)).toThrow(FakeDreamValidationError);
    expect(() => bodyByteLength(body)).toThrow('upload body must be a Blob');
  });
});

describe('uploadFile', () => {
  it('uploads bytes to data/ with the right query and content type', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({
        workspace: 'demo',
        target: 'data',
        name: 'prices.csv',
        bytes: 8,
        sha256: 'a'.repeat(64),
        path: '/tmp/prices.csv',
        created: true,
        replaced: false,
      }),
    );
    const http = transportWith(mock);
    const result = await uploadFile(http, 'demo', uploadInput());
    expect(result.created).toBe(true);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/files?target=data&name=prices.csv',
    );
    expect(mock.last.init.method).toBe('POST');
    expect(mock.last.headers['content-type']).toBe('application/octet-stream');
    expect(mock.last.body).toBe('a,b\n1,2\n');
  });

  it('uploads to infer/data', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(http, 'demo', uploadInput({ target: 'infer/data' }));
    expect(mock.last.url).toContain('target=infer%2Fdata');
  });

  it('uploads to meta/scripts', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(
      http,
      'demo',
      uploadInput({ target: 'meta/scripts', name: 'step.py', body: 'print(1)\n' }),
    );
    expect(mock.last.url).toContain('target=meta%2Fscripts');
    expect(mock.last.url).toContain('name=step.py');
  });

  it('sends overwrite=1 for a replacement', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(http, 'demo', uploadInput({ overwrite: true }));
    expect(mock.last.url).toContain('overwrite=1');
  });

  it('sends overwrite=0 when explicitly disabled', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(http, 'demo', uploadInput({ overwrite: false }));
    expect(mock.last.url).toContain('overwrite=0');
  });

  it('omits overwrite when it is not provided', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(http, 'demo', uploadInput());
    expect(mock.last.url).not.toContain('overwrite');
  });

  it('encodes the workspace name and the file name', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(
      http,
      '工作 区',
      uploadInput({ name: 'my file#1.csv' }),
    );
    expect(mock.last.url).toContain(
      '/v1/workspaces/%E5%B7%A5%E4%BD%9C%20%E5%8C%BA/files',
    );
    expect(mock.last.url).toContain('name=my+file%231.csv');
  });

  it('accepts a Blob body', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    await uploadFile(http, 'demo', uploadInput({ body: new Blob(['abc']) }));
    expect(mock.last.body).toBeInstanceOf(Blob);
  });

  it('accepts an ArrayBuffer body', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    const buffer = new ArrayBuffer(4);
    await uploadFile(http, 'demo', uploadInput({ body: buffer }));
    expect(mock.last.body).toBe(buffer);
  });

  it('accepts a typed array body', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = transportWith(mock);
    const view = new Uint8Array([1, 2, 3]);
    await uploadFile(http, 'demo', uploadInput({ body: view }));
    expect(mock.last.body).toBe(view);
  });

  it('rejects an unknown target at runtime', () => {
    const http = transportWith(new FetchMock());
    const input = uploadInput({ target: 'elsewhere' as UploadInput['target'] });
    expect(() => uploadFile(http, 'demo', input)).toThrow(
      'target must be one of data, infer/data, meta/scripts',
    );
  });

  it('rejects an empty name', () => {
    const http = transportWith(new FetchMock());
    expect(() => uploadFile(http, 'demo', uploadInput({ name: '' }))).toThrow(
      'upload name must not be empty',
    );
  });

  it('rejects a whitespace-only name', () => {
    const http = transportWith(new FetchMock());
    expect(() => uploadFile(http, 'demo', uploadInput({ name: '   ' }))).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a non-string name at runtime', () => {
    const http = transportWith(new FetchMock());
    const input = uploadInput({ name: 7 as unknown as string });
    expect(() => uploadFile(http, 'demo', input)).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects an undefined body at runtime', () => {
    const http = transportWith(new FetchMock());
    const input = uploadInput({ body: undefined as unknown as UploadInput['body'] });
    expect(() => uploadFile(http, 'demo', input)).toThrow(
      'upload body must not be empty',
    );
  });

  it('rejects a null body at runtime', () => {
    const http = transportWith(new FetchMock());
    const input = uploadInput({ body: null as unknown as UploadInput['body'] });
    expect(() => uploadFile(http, 'demo', input)).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects an empty string body', () => {
    const http = transportWith(new FetchMock());
    expect(() => uploadFile(http, 'demo', uploadInput({ body: '' }))).toThrow(
      'upload body must not be empty',
    );
  });

  it('rejects an empty Blob body', () => {
    const http = transportWith(new FetchMock());
    expect(() =>
      uploadFile(http, 'demo', uploadInput({ body: new Blob([]) })),
    ).toThrow('upload body must not be empty');
  });

  it('rejects a body above the 64 MiB limit', () => {
    const http = transportWith(new FetchMock());
    const body = new ArrayBuffer(MAX_UPLOAD_BYTES + 1);
    expect(() => uploadFile(http, 'demo', uploadInput({ body }))).toThrow(
      `upload body must be at most ${MAX_UPLOAD_BYTES} bytes`,
    );
  });
});
