export const PACKAGE_VERSION = '2.1.0';
export const DEFAULT_BASE_URL = 'http://127.0.0.1:8899';
export const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;

export const ERROR_CODES = {
  kInvalidArgument: { number: 1000, httpStatus: 400, exitCode: 2 },
  kNotFound: { number: 1001, httpStatus: 404, exitCode: 3 },
  kConflict: { number: 1002, httpStatus: 409, exitCode: 3 },
  kParseError: { number: 1003, httpStatus: 400, exitCode: 2 },
  kIoError: { number: 1004, httpStatus: 500, exitCode: 4 },
  kDatabaseError: { number: 1005, httpStatus: 500, exitCode: 4 },
  kAlgorithmUnavailable: { number: 2000, httpStatus: 409, exitCode: 5 },
  kTrainingFailed: { number: 2001, httpStatus: 422, exitCode: 5 },
  kCancelled: { number: 2002, httpStatus: 499, exitCode: 6 },
  kModelLoadFailed: { number: 2003, httpStatus: 422, exitCode: 5 },
  kInferenceFailed: { number: 2004, httpStatus: 422, exitCode: 5 },
  kNotImplemented: { number: 2005, httpStatus: 501, exitCode: 5 },
  kPreprocessFailed: { number: 2006, httpStatus: 422, exitCode: 5 },
  kScriptRejected: { number: 2007, httpStatus: 400, exitCode: 5 },
  kDeviceUnavailable: { number: 2008, httpStatus: 409, exitCode: 5 },
  kResourceLimitExceeded: { number: 3000, httpStatus: 429, exitCode: 5 },
  kInternal: { number: 5000, httpStatus: 500, exitCode: 5 },
} as const;

export type ErrorCodeName = keyof typeof ERROR_CODES;

export const ERROR_CODE_BY_NUMBER: Readonly<Record<number, ErrorCodeName>> = Object.fromEntries(
  Object.entries(ERROR_CODES).map(([name, value]) => [value.number, name as ErrorCodeName]),
);

export const PAGE_LIMITS = {
  models: { defaultLimit: 100, maxLimit: 500 },
  jobs: { defaultLimit: 100, maxLimit: 500 },
  inferences: { defaultLimit: 100, maxLimit: 500 },
  evaluation: { defaultLimit: 5000, maxLimit: 5000 },
  inferenceRows: { defaultLimit: 50, maxLimit: 5000 },
  handoff: { defaultLimit: 200, maxLimit: 5000 },
  history: { defaultLimit: 100, maxLimit: 100 },
  search: { defaultLimit: 500, maxLimit: 5000 },
} as const;

export type PageLimitEndpoint = keyof typeof PAGE_LIMITS;

export const SPLITS = ['train', 'verify', 'test'] as const;
export const JOB_STATUSES = ['running', 'succeeded', 'failed', 'cancelled'] as const;
export const VOTING_STRATEGIES = ['single', 'majority', 'weighted_average'] as const;
export const SEARCH_STRATEGIES = [
  'random',
  'grid',
  'bayesian',
  'annealing',
  'annealing-multi',
  'perpetual-csa',
  'quantum-annealing',
] as const;
export const LIBRARIES = ['sklearn', 'lightgbm', 'xgboost', 'torch'] as const;
export const DEVICES = ['auto', 'cpu', 'cuda'] as const;
export const UPLOAD_TARGETS = ['data', 'infer/data', 'meta/scripts'] as const;
