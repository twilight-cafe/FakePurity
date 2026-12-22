import { encodePathSegment } from '../http/base-url';
import { resolvePagination } from '../http/pagination';
import type { HttpTransport } from '../http/transport';
import type {
  InferenceListOptions,
  InferenceResultPage,
  InferenceRowsOptions,
  InferencesPage,
} from '../types/inferences';

export class InferencesResource {
  constructor(private readonly http: HttpTransport) {}

  list(workspace: string, options: InferenceListOptions = {}): Promise<InferencesPage> {
    return this.http.request<InferencesPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/inferences`,
      { query: resolvePagination(options, 'inferences') },
    );
  }

  rows(
    workspace: string,
    resultHash: string,
    options: InferenceRowsOptions = {},
  ): Promise<InferenceResultPage> {
    return this.http.request<InferenceResultPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/inferences/${encodePathSegment(resultHash)}`,
      { query: resolvePagination(options, 'inferenceRows') },
    );
  }
}
