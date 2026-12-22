export { FakeDreamClient, createFakeDreamClient } from './client';
export type { FakeDreamClientOptions } from './client';
export { createClient } from './host';
export type { CreateClientOptions } from './host';
export { main as runCli, USAGE } from './cli';
export type { CliDependencies, CliIO } from './cli';

export {
  AlgorithmUnavailableError,
  DeviceUnavailableError,
  FakeDreamApiError,
  FakeDreamError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
  ScriptRejectedError,
  apiErrorFromPayload,
  errorCodeName,
  exitCodeForErrorCode,
  httpStatusForErrorCode,
} from './errors';
export type { FakeDreamApiErrorInit, FakeDreamProtocolErrorInit } from './errors';

export {
  DEFAULT_BASE_URL,
  DEVICES,
  ERROR_CODES,
  ERROR_CODE_BY_NUMBER,
  JOB_STATUSES,
  LIBRARIES,
  MAX_UPLOAD_BYTES,
  PACKAGE_VERSION,
  PAGE_LIMITS,
  SEARCH_STRATEGIES,
  SPLITS,
  UPLOAD_TARGETS,
  VOTING_STRATEGIES,
} from './constants';
export type { ErrorCodeName, PageLimitEndpoint } from './constants';

export { HttpTransport } from './http/transport';
export type { FetchLike, TransportConfig, TransportRequestOptions } from './http/transport';
export {
  LlmError,
  chatCompletion,
  chatCompletionsEndpoint,
  listModels,
  modelsEndpoint,
} from './llm/client';
export type {
  LlmCallbacks,
  LlmConfig,
  LlmMessage,
  LlmModel,
  LlmModelRequest,
  LlmOptions,
  LlmReasoningEffort,
  LlmRole,
} from './llm/client';
export { normalizeBaseUrl, joinUrl, encodePathSegment } from './http/base-url';
export { buildQuery } from './http/query';
export type { QueryPrimitive, QueryValue } from './http/query';
export { resolvePagination } from './http/pagination';
export type { PaginationInput } from './http/pagination';
export { parseEnvelope, parseJsonResponse } from './http/response';
export { parseEventLine, readNdjson } from './events/ndjson';

export type * from './types/index';
