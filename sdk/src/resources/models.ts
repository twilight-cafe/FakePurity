import { encodePathSegment } from '../http/base-url';
import { resolvePagination } from '../http/pagination';
import type { QueryValue } from '../http/query';
import type { HttpTransport } from '../http/transport';
import type {
  DeleteModelResult,
  EvaluationOptions,
  EvaluationPage,
  ModelListOptions,
  ModelsPage,
} from '../types/models';

export class ModelsResource {
  constructor(private readonly http: HttpTransport) {}

  list(workspace: string, options: ModelListOptions = {}): Promise<ModelsPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'models'),
    };
    if (options.committed !== undefined) query.committed = options.committed;
    if (options.isBest !== undefined) query.is_best = options.isBest;
    if (options.algorithm !== undefined) query.algorithm = options.algorithm;
    return this.http.request<ModelsPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/models`,
      { query },
    );
  }

  evaluation(
    workspace: string,
    hash: string,
    options: EvaluationOptions = {},
  ): Promise<EvaluationPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'evaluation'),
    };
    if (options.split !== undefined) query.split = options.split;
    return this.http.request<EvaluationPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/models/${encodePathSegment(hash)}/evaluation`,
      { query },
    );
  }

  /** Delete an uncommitted model and its evaluation sidecar. */
  remove(workspace: string, hash: string): Promise<DeleteModelResult> {
    return this.http.request<DeleteModelResult>(
      'DELETE',
      `/v1/workspaces/${encodePathSegment(workspace)}/models/${encodePathSegment(hash)}`,
    );
  }
}
