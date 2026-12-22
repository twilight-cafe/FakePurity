import type { JsonObject, JsonValue } from './common';
export interface Health { status: string; version: string; build: string; pid: number; subscribers: number; data_root: string; workspaces: number; events: boolean; }
export interface VersionInfo { version: string; build: string; major: number; minor: number; patch: number; }
export interface VersionCommandResult { version: string; build?: string; major?: number; minor?: number; patch?: number; python?: string; text?: string; }
export interface CommandParameterSpec { name: string; type: string; required: boolean; description: string; default?: JsonValue; }
export interface CommandSpec { name: string; summary: string; description: string; synopsis: string; aliases: string[]; scope_workspace: boolean; positionals: CommandParameterSpec[]; options: CommandParameterSpec[]; examples?: Array<{ args: JsonObject; note: string }>; }
export interface CommandsDocument { count: number; commands: CommandSpec[]; aliases: Record<string, string>; text: string; }
export interface HelpDocument { text: string; }
export interface ConfigEntry { key: string; value: JsonValue; source: string; description: string; }
export interface ConfigResult { entries?: ConfigEntry[]; text: string; key?: string; value?: JsonValue; source?: string; description?: string; }
export interface ConfigSetApplied { key: string; value: JsonValue; }
export interface ConfigSetResult { file: string; applied: ConfigSetApplied[]; text: string; }
export interface DiagnoseCheck { name: string; ok: boolean; detail: string; }
export interface DiagnoseResult { ok: boolean; version: string; checks: DiagnoseCheck[]; text: string; }
export type EmptyArgs = Record<string, never>;
