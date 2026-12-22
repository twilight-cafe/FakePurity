import { FakeDreamClient } from 'fakedream-sdk';
import { describeError } from './errors';

export interface Backend {
  readonly label: string;
  readonly client: FakeDreamClient;
}

const DEFAULT_BASE_URL = 'http://127.0.0.1:8899';

/** Where the address handed over by the launcher is kept between reloads. */
const STORAGE_KEY = 'fakedream.backend.url';

/** Accepts `host:port`, `127.0.0.1:8899` and http(s) URLs; rejects anything else. */
export function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error('请填写 Python 服务器地址');
  }
  const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(withScheme);
  } catch {
    throw new Error(`无法解析地址：${raw}`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('地址必须以 http:// 或 https:// 开头');
  }
  return `${parsed.origin}${parsed.pathname.replace(/\/+$/, '')}`;
}

export async function connectPython(baseUrl: string): Promise<Backend> {
  const normalized = normalizeBaseUrl(baseUrl);
  const client = new FakeDreamClient({ baseUrl: normalized });
  try {
    await client.system.health();
  } catch (error) {
    throw new Error(`无法连接 ${normalized}：${describeError(error)}`);
  }
  return {
    label: normalized,
    client,
  };
}

/**
 * The launcher owns the host process, so the console asks for nothing: it
 * connects on start.  `?backend=` carries the address the launcher chose and is
 * remembered, which keeps a reload and a bookmark on the same host.
 */
export function resolveBaseUrl(search: string = window.location.search): string {
  const requested = new URLSearchParams(search).get('backend');
  if (requested !== null) {
    try {
      const normalized = normalizeBaseUrl(requested);
      remember(normalized);
      return normalized;
    } catch {
      // A malformed ?backend= must not blank the page: fall back to what worked
      // last time, or to the documented default.
    }
  }
  return recall() ?? DEFAULT_BASE_URL;
}

function remember(url: string): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, url);
  } catch {
    // Storage can be switched off; the address in hand is still good enough.
  }
}

function recall(): string | null {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    return stored !== null && stored.length > 0 ? stored : null;
  } catch {
    return null;
  }
}

export { DEFAULT_BASE_URL };
