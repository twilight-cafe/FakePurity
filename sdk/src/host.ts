import { FakeDreamClient, type FakeDreamClientOptions } from './client';

/**
 * The documented constructor.  It stays a separate entry point from
 * `createFakeDreamClient` (the v1-compatible alias) so callers that prefer the
 * newer name do not have to import the client class as well.
 */
export type CreateClientOptions = FakeDreamClientOptions;

export function createClient(options: CreateClientOptions = {}): FakeDreamClient {
  return new FakeDreamClient(options);
}
