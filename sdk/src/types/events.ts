import type { ApiErrorPayload, JsonObject } from './common';
export interface ReadyEvent { event: 'ready'; protocol: string; }
export interface ProgressEvent { event: 'progress'; stage: string; current: number; total: number; message?: string; }
export interface LogEvent { event: 'log'; level: string; message: string; fields?: JsonObject; stage?: string; at?: string; }
export interface HeartbeatEvent { event: 'heartbeat'; }
export interface ResultEvent { event: 'result'; command: string; ok: boolean; exit_code: number; data?: JsonObject; error?: ApiErrorPayload; }
export interface UnknownEvent { event: 'unknown'; name: string; raw: JsonObject; }
export type KnownEvent = ReadyEvent | ProgressEvent | LogEvent | HeartbeatEvent | ResultEvent;
export type FakeDreamEvent = KnownEvent | UnknownEvent;
export interface EventSubscribeOptions { signal?: AbortSignal; headers?: Record<string, string>; onEvent?: (event: FakeDreamEvent) => void; onError?: (error: unknown) => void; onClose?: () => void; }
export interface EventIterateOptions { signal?: AbortSignal; headers?: Record<string, string>; }
export interface EventSubscription { readonly closed: boolean; readonly done: Promise<void>; close(): void; }
