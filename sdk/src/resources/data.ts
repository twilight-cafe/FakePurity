import { encodePathSegment } from '../http/base-url';
import { resolvePagination } from '../http/pagination';
import type { QueryValue } from '../http/query';
import type { HttpTransport } from '../http/transport';
import type {
  DatasetOptions,
  DatasetProbe,
  HandoffOptions,
  HandoffPage,
  HistoryOptions,
  HistoryPage,
} from '../types/data';

export class DataResource {
  constructor(private readonly http: HttpTransport) {}

  handoff(workspace: string, options: HandoffOptions = {}): Promise<HandoffPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'handoff'),
    };
    if (options.table !== undefined) query.table = options.table;
    return this.http.request<HandoffPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/handoff`,
      { query },
    );
  }

  dataset(workspace: string, options: DatasetOptions): Promise<DatasetProbe> {
    return this.http.request<DatasetProbe>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/dataset`,
      { query: { name: options.name, rows: options.rows } },
    );
  }

  history(options: HistoryOptions): Promise<HistoryPage> {
    const query: Record<string, QueryValue> = {
      ...resolvePagination(options, 'history'),
      workspace: options.workspace,
    };
    if (options.startDate !== undefined) query.start_date = options.startDate;
    if (options.endDate !== undefined) query.end_date = options.endDate;
    return this.http.request<HistoryPage>('GET', '/v1/history', { query });
  }
}
