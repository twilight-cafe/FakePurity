import { encodePathSegment } from '../http/base-url';
import type { HttpTransport } from '../http/transport';
import { uploadFile } from '../upload/upload';
import type {
  CopyWorkspaceInput,
  CreateWorkspaceInput,
  RemoveFileOptions,
  RemoveFileResult,
  RemoveWorkspaceOptions,
  RemoveWorkspaceResult,
  UploadInput,
  UploadResult,
  WorkspaceContext,
  WorkspaceFiles,
  WorkspaceInventory,
  WorkspacesList,
} from '../types/workspaces';

export class WorkspacesResource {
  constructor(private readonly http: HttpTransport) {}

  list(): Promise<WorkspacesList> {
    return this.http.request<WorkspacesList>('GET', '/v1/workspaces');
  }

  create(input: CreateWorkspaceInput): Promise<WorkspaceContext> {
    return this.http.request<WorkspaceContext>('POST', '/v1/workspaces', {
      json: {
        name: input.name,
        description: input.description,
        if_exists: input.ifExists,
      },
    });
  }

  /** Clone a whole workspace; every artefact stays inside the new directory. */
  copy(input: CopyWorkspaceInput): Promise<WorkspaceContext> {
    return this.http.request<WorkspaceContext>('POST', '/v1/command', {
      json: {
        name: 'workspace',
        args: {
          action: 'copy',
          name: input.name,
          target: input.target,
          description: input.description,
        },
      },
    });
  }

  get(name: string): Promise<WorkspaceContext> {
    return this.context(name);
  }

  context(name: string): Promise<WorkspaceContext> {
    return this.http.request<WorkspaceContext>(
      'GET',
      `/v1/workspaces/${encodePathSegment(name)}`,
    );
  }

  inventory(name: string): Promise<WorkspaceInventory> {
    return this.http.request<WorkspaceInventory>(
      'GET',
      `/v1/workspaces/${encodePathSegment(name)}/inventory`,
    );
  }

  /** One fixed directory only; the data page should not scan models or results. */
  files(name: string, options: { target?: string } = {}): Promise<WorkspaceFiles> {
    return this.http.request<WorkspaceFiles>(
      'GET',
      `/v1/workspaces/${encodePathSegment(name)}/files`,
      { query: { target: options.target ?? 'data' } },
    );
  }

  remove(name: string, options: RemoveWorkspaceOptions = {}): Promise<RemoveWorkspaceResult> {
    return this.http.request<RemoveWorkspaceResult>(
      'DELETE',
      `/v1/workspaces/${encodePathSegment(name)}`,
      { query: { force: options.force } },
    );
  }

  upload(name: string, input: UploadInput): Promise<UploadResult> {
    return uploadFile(this.http, name, input);
  }

  /** `DELETE /v1/workspaces/<name>/files`: one file from `data/`. */
  removeFile(name: string, options: RemoveFileOptions): Promise<RemoveFileResult> {
    return this.http.request<RemoveFileResult>(
      'DELETE',
      `/v1/workspaces/${encodePathSegment(name)}/files`,
      { query: { target: options.target ?? 'data', name: options.name } },
    );
  }
}
