import { encodePathSegment } from '../http/base-url';
import { resolvePagination } from '../http/pagination';
import type { QueryValue } from '../http/query';
import type { HttpTransport } from '../http/transport';
import type { SearchTrialsOptions, SearchTrialsPage } from '../types/search';

export class SearchResource {
  constructor(private readonly http: HttpTransport) {}

  trials(workspace: string, options: SearchTrialsOptions = {}): Promise<SearchTrialsPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'search'),
    };
    if (options.jobId !== undefined) query.job_id = options.jobId;
    return this.http.request<SearchTrialsPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/search`,
      { query },
    );
  }
}
