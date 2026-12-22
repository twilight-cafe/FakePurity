import type { HttpTransport } from '../http/transport';
import type {
  CommandsDocument,
  Health,
  HelpDocument,
  VersionInfo,
} from '../types/system';

export class SystemResource {
  constructor(private readonly http: HttpTransport) {}

  health(): Promise<Health> {
    return this.http.request<Health>('GET', '/v1/health');
  }

  version(): Promise<VersionInfo> {
    return this.http.request<VersionInfo>('GET', '/v1/version');
  }

  commands(): Promise<CommandsDocument> {
    return this.http.request<CommandsDocument>('GET', '/v1/commands');
  }

  help(command?: string): Promise<HelpDocument> {
    return this.http.request<HelpDocument>('GET', '/v1/help', {
      query: { command },
    });
  }
}
