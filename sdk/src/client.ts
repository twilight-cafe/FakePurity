import { HttpTransport, type TransportConfig } from './http/transport';
import { SystemResource } from './resources/system';
import { WorkspacesResource } from './resources/workspaces';
import { ModelsResource } from './resources/models';
import { JobsResource } from './resources/jobs';
import { InferencesResource } from './resources/inferences';
import { DataResource } from './resources/data';
import { ScriptsResource } from './resources/scripts';
import { SearchResource } from './resources/search';
import { CommandsResource } from './resources/commands';
import { EventsResource } from './resources/events';

/**
 * The Python host is the only host: every request is HTTP against
 * `127.0.0.1`, and there is no in-page engine to select.
 */
export type FakeDreamClientOptions = TransportConfig;

export class FakeDreamClient {
  readonly baseUrl: string;
  readonly system: SystemResource;
  readonly workspaces: WorkspacesResource;
  readonly models: ModelsResource;
  readonly jobs: JobsResource;
  readonly inferences: InferencesResource;
  readonly data: DataResource;
  readonly scripts: ScriptsResource;
  readonly search: SearchResource;
  readonly commands: CommandsResource;
  readonly events: EventsResource;

  constructor(options: FakeDreamClientOptions = {}) {
    const http = new HttpTransport(options);
    this.baseUrl = http.baseUrl;
    this.system = new SystemResource(http);
    this.workspaces = new WorkspacesResource(http);
    this.models = new ModelsResource(http);
    this.jobs = new JobsResource(http);
    this.inferences = new InferencesResource(http);
    this.data = new DataResource(http);
    this.scripts = new ScriptsResource(http);
    this.search = new SearchResource(http);
    this.commands = new CommandsResource(http);
    this.events = new EventsResource(http);
  }
}

export function createFakeDreamClient(options: FakeDreamClientOptions = {}): FakeDreamClient {
  return new FakeDreamClient(options);
}
