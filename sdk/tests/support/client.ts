import { FakeDreamClient, type FakeDreamClientOptions } from '../../src/client';
import type { FetchMock } from './fetch-mock';

export function testClient(
  mock: FetchMock,
  options: Omit<FakeDreamClientOptions, 'fetch'> = {},
): FakeDreamClient {
  return new FakeDreamClient({
    baseUrl: 'http://127.0.0.1:8899',
    fetch: mock.fetch,
    ...options,
  });
}
