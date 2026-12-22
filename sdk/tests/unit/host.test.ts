import { describe, expect, it } from 'vitest';

import { createClient } from '../../src/host';
import { createFakeDreamClient } from '../../src/client';

describe('createClient', () => {
  it('defaults to the local Python host', () => {
    const client = createClient();
    expect(client.baseUrl).toBe('http://127.0.0.1:8899');
    expect(typeof client.system.health).toBe('function');
    expect(typeof client.commands.run).toBe('function');
  });

  it('keeps a normalised base URL', () => {
    const client = createClient({ baseUrl: 'http://127.0.0.1:9000/' });
    expect(client.baseUrl).toBe('http://127.0.0.1:9000');
    expect(typeof client.events.iterate).toBe('function');
  });

  it('stays compatible with the v1 factory', () => {
    const client = createFakeDreamClient({ baseUrl: 'localhost:9100' });
    expect(client.baseUrl).toBe('http://localhost:9100');
    expect(typeof client.workspaces.list).toBe('function');
  });
});
