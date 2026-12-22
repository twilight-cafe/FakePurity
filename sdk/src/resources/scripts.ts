import { encodePathSegment } from '../http/base-url';
import type { HttpTransport } from '../http/transport';
import type { ScriptsPage } from '../types/scripts';

export class ScriptsResource {
  constructor(private readonly http: HttpTransport) {}

  list(workspace: string): Promise<ScriptsPage> {
    return this.http.request<ScriptsPage>(
      'GET',
      `/v1/workspaces/${encodePathSegment(workspace)}/scripts`,
    );
  }
}
