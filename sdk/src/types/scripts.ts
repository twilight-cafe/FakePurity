export interface ScriptFile { name: string; bytes: number; sha256: string; }
export interface ScriptsPage { workspace: string; count: number; scripts: ScriptFile[]; }
