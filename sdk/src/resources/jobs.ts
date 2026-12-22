import { encodePathSegment } from '../http/base-url';
import { resolvePagination } from '../http/pagination';
import type { QueryValue } from '../http/query';
import type { HttpTransport } from '../http/transport';
import type { JobCancelResult, JobListOptions, JobsPage } from '../types/jobs';

export class JobsResource {
  constructor(private readonly http: HttpTransport) {}

  list(workspace: string, options: JobListOptions = {}): Promise<JobsPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'jobs'),
    };
    if (options.status !== undefined) query.status = options.status;
    return this.http.request<JobsPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/jobs`,
      { query },
    );
  }

  cancel(workspace: string, jobId: string): Promise<JobCancelResult> {
    return this.http.request<JobCancelResult>(
      'POST',
      `/v1/workspaces/${encodePathSegment(workspace)}/jobs/${encodePathSegment(jobId)}/cancel`,
    );
  }
}
