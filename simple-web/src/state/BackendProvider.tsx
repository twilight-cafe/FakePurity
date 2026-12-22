import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { connectPython, resolveBaseUrl, type Backend } from '../api/backend';
import { describeError } from '../api/errors';

export type BackendStatus = 'connecting' | 'ready' | 'failed';

interface BackendContextValue {
  backend: Backend | null;
  status: BackendStatus;
  /** The address the last attempt used; the error screen quotes it. */
  address: string;
  error: string | null;
  retry(): void;
}

const BackendContext = createContext<BackendContextValue | null>(null);

/**
 * Connects once on mount.  The host process is started by the launcher before
 * the console is opened, so there is no connection form: a failure here is a
 * dead host, and the only sensible action is to try again.
 */
export function BackendProvider({ children }: { children: ReactNode }) {
  const [backend, setBackend] = useState<Backend | null>(null);
  const [status, setStatus] = useState<BackendStatus>('connecting');
  const [address, setAddress] = useState<string>(() => resolveBaseUrl());
  const [error, setError] = useState<string | null>(null);

  const connect = useCallback(async (baseUrl: string) => {
    setAddress(baseUrl);
    setStatus('connecting');
    setError(null);
    try {
      const next = await connectPython(baseUrl);
      setBackend(next);
      setStatus('ready');
    } catch (failure) {
      setBackend(null);
      setError(describeError(failure));
      setStatus('failed');
    }
  }, []);

  const retry = useCallback(() => {
    void connect(address);
  }, [connect, address]);

  useEffect(() => {
    void connect(resolveBaseUrl());
  }, [connect]);

  const value = useMemo(
    () => ({ backend, status, address, error, retry }),
    [backend, status, address, error, retry],
  );

  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>;
}

export function useBackend(): BackendContextValue {
  const value = useContext(BackendContext);
  if (value === null) {
    throw new Error('useBackend must be used inside BackendProvider');
  }
  return value;
}

/** Every page below the gate has a live client; callers get a non-null one. */
export function useClient() {
  const { backend } = useBackend();
  if (backend === null) {
    throw new Error('no backend connected');
  }
  return backend.client;
}
