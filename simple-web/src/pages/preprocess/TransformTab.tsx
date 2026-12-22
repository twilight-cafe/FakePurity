import { useEffect, useMemo, useRef, useState, type HTMLAttributes } from 'react';
import {
  Alert,
  App,
  AutoComplete,
  Button,
  Empty,
  Input,
  InputNumber,
  Modal,
  Select,
  Space,
  Switch,
  Table,
  Tag,
  Typography,
} from 'antd';
import {
  ArrowLeftOutlined,
  CodeOutlined,
  DeleteOutlined,
  EditOutlined,
  EyeOutlined,
  FolderOutlined,
  HolderOutlined,
  PlusOutlined,
  RobotOutlined,
  SearchOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons';
import type {
  DatasetColumn,
  HandoffColumn,
  ParameterSpec,
  PreprocessResult,
  PreprocessStep,
  StepCatalog,
  StepCategory,
  StepColumn,
} from 'fakedream-sdk';
import { useClient } from '../../state/BackendProvider';
import { useWorkspace } from '../WorkspaceLayout';
import { describeError } from '../../api/errors';
import type { PreprocessChainStep } from '../../api/settings';
import { summarizeParams } from '../../lib/format';
import ParamFields, {
  compactParameters,
  defaultsFor,
  isMissing,
  type ParameterValues,
} from '../../components/ParamFields';
import CodeEditor from '../../components/CodeEditor';
import AiConfigModal from '../../components/AiConfigModal';
import StopTaskButton from '../../components/StopTaskButton';
import type { PreprocessConfig } from '../../llm/page-config';

const { Text, Paragraph } = Typography;

type FlowKind = 'builtin' | 'pandas' | 'python';
type LibraryKind = Exclude<FlowKind, 'python'>;

interface ChainStep {
  id: string;
  kind: FlowKind;
  type: string;
  name: string;
  params: ParameterValues;
  source?: string;
  isSplit: boolean;
  title: string;
  category: string;
}

interface LibraryItem {
  key: string;
  kind: LibraryKind;
  name: string;
  title: string;
  summary: string;
  category: string;
  subcategory?: string;
  signature: string;
  params: ParameterSpec[];
}

interface StructureTable {
  table: string;
  rows: number;
  columns: HandoffColumn[];
}

const KIND_LABELS: Record<FlowKind, string> = {
  builtin: '内置',
  pandas: 'pandas',
  python: '自定义',
};

const SCRIPT_PLACEHOLDER = `def run(ctx, df):
    # pd / np 已注入；ctx.param / ctx.state / ctx.log 可用
    ctx.log(f'{len(df)} row(s), {len(df.columns)} column(s)')
    return df
`;

let counter = 0;
const nextId = () => {
  counter += 1;
  return `flow-${counter}`;
};

/** Restore the saved chain: the ids are local, the recipe is persisted. */
function chainFromSettings(steps: PreprocessChainStep[]): ChainStep[] {
  return steps.map((step) => ({
    id: nextId(),
    kind: step.kind,
    type: step.type,
    name: step.name,
    params: { ...step.params },
    ...(step.kind === 'python' ? { source: step.source ?? '' } : {}),
    isSplit: step.isSplit,
    title: step.title,
    category: step.category,
  }));
}

function chainToSettings(chain: ChainStep[]): PreprocessChainStep[] {
  return chain.map((step) => ({
    kind: step.kind,
    type: step.type,
    name: step.name,
    params: { ...step.params },
    ...(step.kind === 'python' ? { source: step.source ?? '' } : {}),
    isSplit: step.isSplit,
    title: step.title,
    category: step.category,
  }));
}

function toPreprocessSteps(chain: ChainStep[]): PreprocessStep[] {
  return chain.map((step) => {
    if (step.kind === 'pandas') {
      return { type: 'pandas', op: step.type, params: step.params };
    }
    if (step.kind === 'python') {
      return {
        type: 'python',
        name: step.name,
        params: step.params,
        source: step.source,
        ...(step.isSplit ? { is_split: true } : {}),
      };
    }
    return { type: step.type, params: step.params };
  }) as unknown as PreprocessStep[];
}

type SplitMode = 'column' | 'random' | 'stratified' | 'time' | 'group';
type SplitTarget = 'train' | 'verify' | 'test';

interface SplitDocument {
  by: SplitMode;
  column?: string;
  assign?: Record<string, SplitTarget>;
  train?: number;
  verify?: number;
  test?: number;
  seed?: number;
}

const SPLIT_METHODS: Array<{ value: SplitMode; label: string }> = [
  { value: 'column', label: '按列取值' },
  { value: 'random', label: '按比例随机' },
  { value: 'stratified', label: '分层' },
  { value: 'time', label: '时间序列' },
  { value: 'group', label: '按组' },
];

const DEFAULT_SPLIT: SplitDocument = {
  by: 'random',
  train: 0.7,
  verify: 0.15,
  test: 0.15,
  seed: 0,
};

function splitDocument(value: unknown): SplitDocument {
  if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
    const document = value as SplitDocument;
    if (SPLIT_METHODS.some((method) => method.value === document.by)) {
      // Keep only the keys the selected mode actually reads.  A random split
      // must not carry a stale split column or assignment around.
      if (document.by === 'column') {
        return {
          by: 'column',
          column: document.column,
          assign: document.assign === undefined ? undefined : { ...document.assign },
        };
      }
      if (document.by === 'random') {
        return {
          by: 'random',
          train: document.train,
          verify: document.verify,
          test: document.test,
          seed: document.seed,
        };
      }
      return {
        by: document.by,
        column: document.column,
        train: document.train,
        verify: document.verify,
        test: document.test,
        seed: document.seed,
      };
    }
  }
  return { ...DEFAULT_SPLIT };
}

function splitTargets(includeTest: boolean): Array<{ value: SplitTarget; label: string }> {
  const options: Array<{ value: SplitTarget; label: string }> = [
    { value: 'train', label: 'train' },
    { value: 'verify', label: 'verify' },
  ];
  if (includeTest) {
    options.push({ value: 'test', label: 'test' });
  }
  return options;
}

interface SplitEditorProps {
  value: unknown;
  test: boolean;
  columns: StepColumn[];
  datasetColumns: DatasetColumn[];
  onChange(document: SplitDocument): void;
  onTestChange(test: boolean): void;
}

function SplitParamsEditor({
  value,
  test,
  columns,
  datasetColumns,
  onChange,
  onTestChange,
}: SplitEditorProps) {
  const document = splitDocument(value);
  const columnNames = columns.map((column) => column.name);
  const distinct =
    datasetColumns.find((column) => column.name === document.column)?.distinct ?? [];
  const assignments = Object.entries(document.assign ?? {}).map(([value, split]) => ({
    value,
    split,
  }));
  const update = (patch: Partial<SplitDocument>) => onChange({ ...document, ...patch });
  const toggleTest = (next: boolean) => {
    const nextAssignments =
      document.assign === undefined
        ? undefined
        : Object.fromEntries(
            Object.entries(document.assign).map(([key, target]) => [
              key,
              !next && target === 'test' ? 'verify' : target,
            ]),
          );
    onTestChange(next);
    onChange({
      ...document,
      assign: nextAssignments as Record<string, SplitTarget> | undefined,
      test: next && document.test === undefined ? 0.15 : document.test,
    });
  };
  const changeMode = (mode: SplitMode) => {
    if (mode === 'column') {
      const column = document.column ?? columnNames[0];
      const values =
        datasetColumns.find((entry) => entry.name === column)?.distinct ?? [];
      const assigned: Record<string, SplitTarget> = {};
      values.forEach((entry, index) => {
        if (assigned[entry] === undefined) {
          assigned[entry] = test
            ? (['train', 'verify', 'test'] as SplitTarget[])[Math.min(index, 2)]
            : index % 2 === 0
              ? 'train'
              : 'verify';
        }
      });
      onChange({ by: mode, column, assign: assigned });
      return;
    }
    if (mode === 'random') {
      onChange({
        by: mode,
        train: document.train ?? 0.7,
        verify: document.verify ?? 0.15,
        test: document.test ?? 0.15,
        seed: document.seed ?? 0,
      });
      return;
    }
    onChange({
      by: mode,
      column: document.column ?? columnNames[0],
      train: document.train ?? 0.7,
      verify: document.verify ?? 0.15,
      test: document.test ?? 0.15,
      seed: document.seed ?? 0,
    });
  };
  const chooseColumn = (column: string) => {
    const values = datasetColumns.find((entry) => entry.name === column)?.distinct ?? [];
    const assigned: Record<string, SplitTarget> = {};
    values.forEach((entry, index) => {
      if (assigned[entry] === undefined) {
        assigned[entry] = test
          ? (['train', 'verify', 'test'] as SplitTarget[])[Math.min(index, 2)]
          : index % 2 === 0
            ? 'train'
            : 'verify';
      }
    });
    update({ column, assign: assigned });
  };
  const changeAssignment = (index: number, patch: { value?: string; split?: SplitTarget }) => {
    const next = assignments.map((entry, position) =>
      position === index ? { ...entry, ...patch } : entry,
    );
    update({
      assign: Object.fromEntries(next.map((entry) => [entry.value, entry.split])),
    });
  };
  const removeAssignment = (index: number) => {
    update({
      assign: Object.fromEntries(
        assignments.filter((_entry, position) => position !== index).map((entry) => [
          entry.value,
          entry.split,
        ]),
      ),
    });
  };
  const addAssignment = () => {
    const nextValue = `value_${assignments.length + 1}`;
    update({
      assign: Object.fromEntries([
        ...assignments.map((entry) => [entry.value, entry.split]),
        [nextValue, 'train'],
      ]),
    });
  };

  return (
    <div className="split-editor">
      <div className="split-editor-grid">
        <label>切分方式</label>
        <Select
          value={document.by}
          options={SPLIT_METHODS}
          onChange={(mode: SplitMode) => changeMode(mode)}
          data-testid="split-method"
        />
        <label>输出测试集</label>
        <div>
          <Switch checked={test} onChange={toggleTest} data-testid="split-test" />
          <span className="hint" style={{ marginLeft: 8 }}>
            关闭后只输出 train 与 verify
          </span>
        </div>
      </div>

      {document.by === 'column' ? (
        <>
          <div className="split-editor-grid">
            <label>切分列</label>
            <Select
              showSearch
              value={document.column}
              options={columnNames.map((name) => ({ value: name, label: name }))}
              onChange={chooseColumn}
              placeholder="选择列"
              data-testid="split-column"
            />
          </div>
          <div className="split-editor-assign-head">
            <Text strong style={{ fontSize: 12.5 }}>
              取值映射
            </Text>
            <Text type="secondary" style={{ fontSize: 12 }}>
              每个取值指定 train / verify{test ? ' / test' : ''}
            </Text>
          </div>
          <Table
            size="small"
            rowKey="value"
            pagination={false}
            dataSource={assignments}
            locale={{ emptyText: '选择切分列后自动列出取值' }}
            columns={[
              {
                title: '原始取值',
                render: (_value, entry, index) => (
                  <AutoComplete
                    value={entry.value}
                    options={distinct.map((value) => ({ value }))}
                    onChange={(value) => changeAssignment(index, { value })}
                    placeholder="选择或输入取值"
                    style={{ width: '100%' }}
                  />
                ),
              },
              {
                title: '目标',
                width: 130,
                render: (_value, entry, index) => (
                  <Select
                    value={entry.split}
                    options={splitTargets(test)}
                    onChange={(value: SplitTarget) =>
                      changeAssignment(index, { split: value })
                    }
                    style={{ width: '100%' }}
                  />
                ),
              },
              {
                title: '',
                width: 44,
                render: (_value, _entry, index) => (
                  <Button
                    type="text"
                    danger
                    size="small"
                    icon={<DeleteOutlined />}
                    aria-label={`删除取值映射 ${index + 1}`}
                    onClick={() => removeAssignment(index)}
                  />
                ),
              },
            ]}
          />
          <Button size="small" icon={<PlusOutlined />} onClick={addAssignment}>
            添加映射
          </Button>
        </>
      ) : (
        <>
          {document.by === 'random' ? null : (
            <div className="split-editor-grid">
              <label>
                {document.by === 'stratified'
                  ? '分层列'
                  : document.by === 'time'
                    ? '时间列'
                    : '分组列'}
              </label>
              <Select
                showSearch
                value={document.column}
                options={columnNames.map((name) => ({ value: name, label: name }))}
                onChange={(column) => update({ column })}
                placeholder="选择列"
                data-testid="split-column"
              />
            </div>
          )}
          <div className="split-editor-grid">
            <label>比例 / 行数</label>
            <Space wrap size={8}>
              <InputNumber
                addonBefore="train"
                min={0}
                step={0.05}
                value={document.train}
                onChange={(value) => update({ train: value ?? 0 })}
              />
              <InputNumber
                addonBefore="verify"
                min={0}
                step={0.05}
                value={document.verify}
                onChange={(value) => update({ verify: value ?? 0 })}
              />
              {test ? (
                <InputNumber
                  addonBefore="test"
                  min={0}
                  step={0.05}
                  value={document.test}
                  onChange={(value) => update({ test: value ?? 0 })}
                />
              ) : null}
              <InputNumber
                addonBefore="seed"
                min={0}
                step={1}
                value={document.seed}
                onChange={(value) => update({ seed: value ?? 0 })}
              />
            </Space>
          </div>
        </>
      )}
    </div>
  );
}

export default function TransformTab() {
  const {
    workspace,
    context,
    reload,
    revision,
    settings,
    persist,
    openLlmSettings,
  } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();

  const [catalog, setCatalog] = useState<StepCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [files, setFiles] = useState<string[]>([]);
  const [source, setSource] = useState<string | undefined>(
    () => settings.preprocess.source || undefined,
  );
  const [label, setLabel] = useState(() => settings.preprocess.label);
  const [datasetColumns, setDatasetColumns] = useState<DatasetColumn[]>([]);
  const [chain, setChain] = useState<ChainStep[]>(() =>
    chainFromSettings(settings.preprocess.steps),
  );
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<PreprocessResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const [aiOpen, setAiOpen] = useState(false);

  const [builtinOpen, setBuiltinOpen] = useState(false);
  const [builtinSearch, setBuiltinSearch] = useState('');
  const [builtinCategory, setBuiltinCategory] = useState<string | null>(null);
  const [builtinSubcategory, setBuiltinSubcategory] = useState<string | null>(null);
  const [builtinItem, setBuiltinItem] = useState<LibraryItem | null>(null);
  const [builtinValues, setBuiltinValues] = useState<ParameterValues>({});
  const [builtinEditId, setBuiltinEditId] = useState<string | null>(null);

  const [scriptOpen, setScriptOpen] = useState(false);
  const [scriptName, setScriptName] = useState('');
  const [scriptSource, setScriptSource] = useState(SCRIPT_PLACEHOLDER);
  const [scriptSplit, setScriptSplit] = useState(false);
  const [scriptEditId, setScriptEditId] = useState<string | null>(null);

  const [previewOpen, setPreviewOpen] = useState(false);
  const [structure, setStructure] = useState<StructureTable[] | null>(null);
  const [structureLoading, setStructureLoading] = useState(false);
  const [structureError, setStructureError] = useState<string | null>(null);
  const [dragIndex, setDragIndex] = useState<number | null>(null);

  useEffect(() => {
    const load = async () => {
      try {
        const document = (await client.commands.preprocess({
          workspace,
          action: 'catalog',
        })) as unknown as StepCatalog;
        setCatalog(document);
        setCatalogError(null);
      } catch (failure) {
        setCatalogError(describeError(failure));
      }
    };
    void load();
  }, [client, workspace, revision]);

  useEffect(() => {
    const loadFiles = async () => {
      try {
        const listing = await client.workspaces.files(workspace, { target: 'data' });
        const supported = ['.csv', '.tsv', '.tab', '.txt', '.json', '.jsonl', '.ndjson', '.parquet'];
        const names = listing.files
          .filter(
            (file) =>
              !file.bookkeeping &&
              supported.some((suffix) => file.name.toLowerCase().endsWith(suffix)),
          )
          .map((file) => file.name.replace(/^data\//, ''));
        setFiles(names);
        setSource((current) =>
          current !== undefined && names.includes(current) ? current : names[0],
        );
      } catch (failure) {
        setError(describeError(failure));
      }
    };
    void loadFiles();
  }, [client, workspace, revision]);

  useEffect(() => {
    if (source === undefined) {
      setDatasetColumns([]);
      return;
    }
    const probe = async () => {
      try {
        const document = await client.data.dataset(workspace, { name: source, rows: 200 });
        setDatasetColumns(document.columns);
        setLabel((current) => {
          if (current.length > 0) {
            return current;
          }
          return document.columns.find((column) => column.name === 'label')?.name ?? '';
        });
      } catch (failure) {
        setDatasetColumns([]);
        setError(describeError(failure));
      }
    };
    void probe();
  }, [client, workspace, source]);

  // The recipe is the expensive thing to retype; save it as the user edits.
  const saveRecipe = useRef<() => void>(() => {});
  saveRecipe.current = () => {
    void persist((current) => ({
      ...current,
      preprocess: {
        source: source ?? '',
        label,
        steps: chainToSettings(chain),
      },
    })).catch((failure) => setError(describeError(failure)));
  };
  useEffect(() => {
    const timer = window.setTimeout(() => saveRecipe.current(), 600);
    return () => window.clearTimeout(timer);
  }, [source, label, chain, persist]);
  // Leaving the page before the debounce fires must not lose the edit.
  useEffect(() => () => saveRecipe.current(), []);

  const categories: StepCategory[] = catalog?.categories ?? [];

  const library = useMemo<LibraryItem[]>(() => {
    const merged = new Map<string, LibraryItem>();
    for (const entry of catalog?.steps ?? []) {
      if (entry.name === 'split' && entry.type !== 'split') {
        continue;
      }
      merged.set(`builtin:${entry.name}`, {
        key: `builtin:${entry.name}`,
        kind: 'builtin',
        name: String(entry.name),
        title: String(entry.title ?? entry.name),
        summary: String(entry.summary ?? ''),
        category: String(entry.category ?? 'columns'),
        subcategory:
          entry.subcategory === undefined ? undefined : String(entry.subcategory),
        signature: String(entry.pandas ?? ''),
        params: entry.params ?? [],
      });
    }
    for (const operation of catalog?.pandas?.operations ?? []) {
      if (operation.builtin && merged.has(`builtin:${operation.builtin}`)) {
        continue;
      }
      merged.set(`pandas:${operation.name}`, {
        key: `pandas:${operation.name}`,
        kind: 'pandas',
        name: operation.name,
        title: operation.title,
        summary: operation.summary,
        category: operation.category,
        signature: operation.signature,
        params: operation.params,
      });
    }
    return [...merged.values()];
  }, [catalog]);

  const categoryList = useMemo(() => {
    const known = new Map(categories.map((category) => [category.key, category]));
    for (const item of library) {
      if (!known.has(item.category)) {
        known.set(item.category, {
          key: item.category,
          label: item.category,
          summary: '',
        });
      }
    }
    return [...known.values()].filter((category) =>
      library.some((item) => item.category === category.key),
    );
  }, [categories, library]);

  const subcategoryList = useMemo(() => {
    if (builtinCategory === null) {
      return [];
    }
    const declared =
      categoryList.find((category) => category.key === builtinCategory)?.subcategories ?? [];
    const categoryItems = library.filter((item) => item.category === builtinCategory);
    const keys = new Set(
      categoryItems
        .filter((item) => item.subcategory)
        .map((item) => item.subcategory as string),
    );
    if (declared.length === 0 && keys.size === 0) {
      return [];
    }
    const entries =
      declared.length > 0
        ? [...declared]
        : [...keys].map((key) => ({ key, label: key, summary: '' }));
    const known = new Set(entries.map((entry) => entry.key));
    if (categoryItems.some((item) => !item.subcategory || !known.has(item.subcategory))) {
      entries.push({ key: '__other__', label: '未分类', summary: '' });
    }
    return entries;
  }, [builtinCategory, categoryList, library]);

  const visibleItems = useMemo(() => {
    if (builtinCategory === null) {
      return [];
    }
    if (subcategoryList.length > 0 && builtinSubcategory === null) {
      return [];
    }
    const known = new Set(
      subcategoryList
        .filter((entry) => entry.key !== '__other__')
        .map((entry) => entry.key),
    );
    const subcategoryOf = (item: LibraryItem) =>
      item.subcategory && known.has(item.subcategory) ? item.subcategory : '__other__';
    return library.filter(
      (item) =>
        item.category === builtinCategory &&
        (builtinSubcategory === null || subcategoryOf(item) === builtinSubcategory),
    );
  }, [builtinCategory, builtinSubcategory, library, subcategoryList]);

  const searchResults = useMemo(() => {
    const query = builtinSearch.trim().toLowerCase();
    if (query.length === 0) {
      return [];
    }
    return library.filter((item) =>
      [item.title, item.name, item.summary, item.category, item.subcategory ?? ''].some(
        (value) => value.toLowerCase().includes(query),
      ),
    );
  }, [builtinSearch, library]);

  const columns: StepColumn[] = useMemo(() => {
    if (datasetColumns.length > 0) {
      return datasetColumns.map((column) => ({
        name: column.name,
        kind: column.kind,
        role: 'feature',
      }));
    }
    if (catalog?.columns !== undefined && catalog.columns.length > 0) {
      return catalog.columns;
    }
    return (result?.columns ?? []).map((column) => ({
      name: column.name,
      kind: column.kind,
      role: column.role,
    }));
  }, [catalog, datasetColumns, result]);

  const columnNames = useMemo(() => columns.map((column) => column.name), [columns]);

  const missingFor = (step: ChainStep): string[] => {
    if (step.kind === 'python') {
      return [];
    }
    const item = library.find((entry) => entry.key === `${step.kind}:${step.type}`);
    return (item?.params ?? [])
      .filter((spec) => isMissing(spec, step.params[spec.name]))
      .map((spec) => spec.name);
  };

  const gaps = useMemo(
    () =>
      chain.flatMap((step, index) =>
        missingFor(step).map((param) => ({ index, step: step.title, param })),
      ),
    [chain, library],
  );

  const markEdited = () => {
    setResult(null);
    setDirty(true);
  };

  const openBuiltin = () => {
    setBuiltinEditId(null);
    setBuiltinSearch('');
    setBuiltinCategory(null);
    setBuiltinSubcategory(null);
    setBuiltinItem(null);
    setBuiltinValues({});
    setBuiltinOpen(true);
  };

  const openBuiltinEdit = (step: ChainStep) => {
    const item = library.find((entry) => entry.key === `${step.kind}:${step.type}`) ?? null;
    setBuiltinEditId(step.id);
    setBuiltinSearch('');
    setBuiltinCategory(item?.category ?? step.category ?? null);
    setBuiltinSubcategory(item?.subcategory ?? null);
    setBuiltinItem(item);
    setBuiltinValues(item === null ? { ...step.params } : { ...defaultsFor(item.params), ...step.params });
    setBuiltinOpen(true);
  };

  const chooseBuiltinCategory = (key: string) => {
    setBuiltinCategory(key);
    setBuiltinSubcategory(null);
    setBuiltinItem(null);
  };

  const chooseBuiltinItem = (item: LibraryItem) => {
    setBuiltinCategory(item.category);
    setBuiltinSubcategory(item.subcategory ?? null);
    setBuiltinItem(item);
    setBuiltinValues(defaultsFor(item.params));
  };

  const commitBuiltin = () => {
    if (builtinItem === null) {
      message.error('先选择一个脚本');
      return;
    }
    const missing = builtinItem.params
      .filter((spec) => isMissing(spec, builtinValues[spec.name]))
      .map((spec) => spec.name);
    if (missing.length > 0) {
      message.error(`还需要参数：${missing.join('、')}`);
      return;
    }
    const params = compactParameters(builtinItem.params, builtinValues);
    const isSplit = builtinItem.name === 'split';
    if (isSplit && chain.some((step) => step.isSplit && step.id !== builtinEditId)) {
      message.warning('只能有一个切分脚本');
      return;
    }
    const next: ChainStep = {
      id: builtinEditId ?? nextId(),
      kind: builtinItem.kind,
      type: builtinItem.name,
      name: builtinItem.name,
      params,
      isSplit,
      title: builtinItem.title,
      category: builtinItem.category,
    };
    setChain((previous) =>
      builtinEditId === null
        ? [...previous, next]
        : previous.map((step) => (step.id === builtinEditId ? next : step)),
    );
    markEdited();
    setBuiltinOpen(false);
  };

  const openScript = () => {
    setScriptEditId(null);
    setScriptName(`custom_step_${chain.length + 1}`);
    setScriptSource(SCRIPT_PLACEHOLDER);
    setScriptSplit(false);
    setScriptOpen(true);
  };

  const openScriptEdit = (step: ChainStep) => {
    setScriptEditId(step.id);
    setScriptName(step.name);
    setScriptSource(step.source ?? '');
    setScriptSplit(step.isSplit);
    setScriptOpen(true);
  };

  const commitScript = () => {
    if (scriptName.trim().length === 0) {
      message.error('给脚本起一个名字');
      return;
    }
    if (scriptSource.trim().length === 0) {
      message.error('脚本源码不能为空');
      return;
    }
    if (scriptSplit && chain.some((step) => step.isSplit && step.id !== scriptEditId)) {
      message.warning('只能有一个切分脚本');
      return;
    }
    const next: ChainStep = {
      id: scriptEditId ?? nextId(),
      kind: 'python',
      type: 'python',
      name: scriptName.trim(),
      params: {},
      source: scriptSource,
      isSplit: scriptSplit,
      title: scriptName.trim(),
      category: 'custom',
    };
    setChain((previous) =>
      scriptEditId === null
        ? [...previous, next]
        : previous.map((step) => (step.id === scriptEditId ? next : step)),
    );
    markEdited();
    setScriptOpen(false);
  };

  const removeStep = (id: string) => {
    setChain((previous) => previous.filter((step) => step.id !== id));
    markEdited();
  };

  const moveStep = (from: number, to: number) => {
    setChain((previous) => {
      if (from === to || from < 0 || to < 0 || from >= previous.length || to >= previous.length) {
        return previous;
      }
      const next = [...previous];
      const [item] = next.splice(from, 1);
      next.splice(to, 0, item);
      return next;
    });
    markEdited();
    setDragIndex(null);
  };

  const submit = async () => {
    setError(null);
    setResult(null);
    if (source === undefined) {
      setError('先上传并选择一个数据文件');
      return;
    }
    if (label.trim().length === 0) {
      setError('请选择标签列');
      return;
    }
    if (chain.length === 0) {
      setError('至少添加一个预处理脚本');
      return;
    }
    if (gaps.length > 0) {
      const first = gaps[0];
      setError(`第 ${first.index + 1} 个脚本「${first.step}」还缺参数：${first.param}`);
      return;
    }
    const splitIndex = chain.findIndex((step) => step.isSplit);
    if (splitIndex < 0) {
      setError('请添加一个切分脚本');
      return;
    }
    if (chain.filter((step) => step.isSplit).length > 1) {
      setError('只能有一个切分脚本');
      return;
    }
    const windowIndex = chain.findIndex(
      (step) => step.kind === 'builtin' && step.type === 'window',
    );
    if (windowIndex > splitIndex) {
      setError('滑动窗口脚本必须放在切分脚本之前');
      return;
    }
    setRunning(true);
    try {
      const steps = toPreprocessSteps(chain);
      const payload = (await client.commands.preprocess({
        workspace,
        action: 'run',
        source,
        label,
        steps,
      })) as unknown as PreprocessResult;
      setResult(payload);
      setDirty(false);
      message.success('预处理完成');
      await reload();
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setRunning(false);
    }
  };

  const applyAiConfig = async (config: PreprocessConfig) => {
    const next: ChainStep[] = config.steps.map((step) => ({
      id: nextId(),
      kind: step.kind,
      type: step.type,
      name: step.name,
      params: { ...step.params },
      isSplit: step.isSplit,
      title: step.title,
      category: step.category,
    }));
    await persist((current) => ({
      ...current,
      preprocess: {
        source: config.source,
        label: config.label,
        steps: chainToSettings(next),
      },
    }));
    setSource(config.source);
    setLabel(config.label);
    setChain(next);
    setResult(null);
    setDirty(true);
  };

  const openPreview = async () => {
    setPreviewOpen(true);
    setStructure(null);
    setStructureError(null);
    setStructureLoading(true);
    try {
      const first = await client.data.handoff(workspace, { limit: 1 });
      if (!first.has_handoff) {
        setStructure([]);
        return;
      }
      const names = first.tables.length > 0 ? first.tables : [first.table];
      const pages = await Promise.all(
        names.map((table) => client.data.handoff(workspace, { table, limit: 1 })),
      );
      setStructure(
        pages.map((page) => ({
          table: page.table,
          rows: page.total,
          columns: page.columns,
        })),
      );
    } catch (failure) {
      setStructureError(describeError(failure));
    } finally {
      setStructureLoading(false);
    }
  };

  const canPreview = context?.has_handoff === true && !dirty && !running;
  const structureTableRows = (structure ?? []).map((table) => ({
    table: table.table,
    rows: table.rows,
    count: table.columns.length,
    names: table.columns.map((column) => column.name).join(', '),
  }));
  const structureRows = (structure ?? []).flatMap((table) =>
    table.columns.map((column) => ({
      table: table.table,
      name: column.name,
      kind: column.kind,
    })),
  );

  const libraryEntry = (item: LibraryItem, showMeta: boolean) => (
    <button
      type="button"
      key={item.key}
      className={`builtin-picker-entry ${builtinItem?.key === item.key ? 'is-active' : ''}`}
      onClick={() => chooseBuiltinItem(item)}
      data-testid={`builtin-script-${item.name}`}
    >
      <span>{item.title}</span>
      <Text type="secondary" style={{ fontSize: 11 }}>
        {showMeta ? `${KIND_LABELS[item.kind]} · ${item.category}` : item.name}
      </Text>
    </button>
  );

  const builtinMissing =
    builtinItem === null || builtinItem.name === 'split'
      ? []
      : builtinItem.params
          .filter((spec) => isMissing(spec, builtinValues[spec.name]))
          .map((spec) => spec.name);

  const resultTables = Object.entries(result?.tables ?? {}).map(([name, table]) => ({
    name,
    rows: table?.rows ?? 0,
    columns: table?.columns ?? 0,
    names: (table?.names ?? []).join(', '),
  }));

  return (
    <>
      <div className="preprocess-toolbar">
        <div className="preprocess-toolbar-field">
          <span className="hint">数据文件</span>
          <Select
            id="preprocess-source"
            style={{ width: 220 }}
            value={source}
            onChange={(value) => {
              setSource(value);
              markEdited();
            }}
            placeholder={files.length === 0 ? '先到数据页上传' : '选择数据文件'}
            options={files.map((name) => ({ value: name, label: name }))}
            showSearch
            optionFilterProp="label"
            data-testid="preprocess-source"
          />
        </div>
        <div className="preprocess-toolbar-field">
          <span className="hint">标签列</span>
          <AutoComplete
            id="preprocess-label"
            style={{ width: 170 }}
            value={label}
            onChange={(value) => {
              setLabel(value);
              markEdited();
            }}
            options={columnNames.map((name) => ({ value: name }))}
            placeholder="目标列"
            data-testid="preprocess-label"
          />
        </div>
        <span className="preprocess-toolbar-spacer" />
        <Button icon={<PlusOutlined />} onClick={openBuiltin} data-testid="add-builtin-step">
          添加内置脚本
        </Button>
        <Button icon={<CodeOutlined />} onClick={openScript} data-testid="add-script-step">
          添加自定义脚本
        </Button>
        <Button
          icon={<RobotOutlined />}
          onClick={() => setAiOpen(true)}
          disabled={catalog === null || source === undefined}
          data-testid="ai-config-open"
        >
          AI 配置
        </Button>
        <Button
          icon={<EyeOutlined />}
          onClick={() => void openPreview()}
          disabled={!canPreview}
          title={canPreview ? undefined : '完成预处理后才能预览最终结构'}
          data-testid="preview-structure"
        >
          预览结构
        </Button>
        <Button
          type="primary"
          icon={<ThunderboltOutlined />}
          loading={running}
          disabled={chain.length === 0}
          onClick={() => void submit()}
          data-testid="transform-run"
        >
          开始预处理
        </Button>
        <StopTaskButton
          workspace={workspace}
          operation="preprocess"
          testId="preprocess-stop"
        />
      </div>

      {catalogError !== null ? (
        <Alert
          type="error"
          showIcon
          message="读取脚本目录失败"
          description={catalogError}
          style={{ marginBottom: 12 }}
        />
      ) : null}

      <Table
        size="small"
        rowKey="id"
        pagination={false}
        dataSource={chain}
        locale={{ emptyText: '还没有预处理脚本。使用上方工具条添加。' }}
        rowClassName={(step) => (step.isSplit ? 'preprocess-row-split' : '')}
        onRow={(step, index) => {
          const position = index ?? 0;
          return {
            draggable: true,
            'data-testid': `chain-row-${position}`,
            onDragStart: () => setDragIndex(position),
            onDragOver: (event) => event.preventDefault(),
            onDrop: (event) => {
              event.preventDefault();
              if (dragIndex !== null) {
                moveStep(dragIndex, position);
              }
            },
            onDragEnd: () => setDragIndex(null),
            style: { cursor: 'grab' },
            title: step.title,
          } as HTMLAttributes<HTMLElement>;
        }}
        columns={[
          {
            title: '#',
            width: 48,
            render: (_value, _step, index) => index + 1,
          },
          {
            title: '脚本',
            render: (_value, step) => (
              <Space size={6}>
                <HolderOutlined style={{ color: '#98a2b3' }} />
                <Text strong>{step.title}</Text>
                <Text type="secondary" style={{ fontSize: 12 }}>
                  {step.name}
                </Text>
              </Space>
            ),
          },
          {
            title: '类型',
            width: 92,
            render: (_value, step) => (
              <Tag color={step.kind === 'python' ? 'purple' : step.kind === 'pandas' ? 'geekblue' : 'blue'}>
                {KIND_LABELS[step.kind]}
              </Tag>
            ),
          },
          {
            title: '切分',
            width: 86,
            render: (_value, step) =>
              step.isSplit ? <Tag color="red">切分脚本</Tag> : <Text type="secondary">—</Text>,
          },
          {
            title: '参数',
            render: (_value, step) => (
              <Text type="secondary" style={{ fontSize: 12 }}>
                {step.kind === 'python' ? '脚本参数为空' : summarizeParams(step.params) || '无参数'}
              </Text>
            ),
          },
          {
            title: '操作',
            width: 112,
            render: (_value, step) => (
              <Space size={2}>
                <Button
                  type="text"
                  size="small"
                  icon={<EditOutlined />}
                  aria-label={`编辑 ${step.name}`}
                  onClick={() =>
                    step.kind === 'python' ? openScriptEdit(step) : openBuiltinEdit(step)
                  }
                />
                <Button
                  type="text"
                  size="small"
                  danger
                  icon={<DeleteOutlined />}
                  aria-label={`删除 ${step.name}`}
                  onClick={() => removeStep(step.id)}
                />
              </Space>
            ),
          },
        ]}
      />

      {gaps.length > 0 ? (
        <Alert
          type="warning"
          showIcon
          style={{ marginTop: 12 }}
          message="有脚本参数尚未填写"
          description={gaps
            .map((gap) => `第 ${gap.index + 1} 个「${gap.step}」缺 ${gap.param}`)
            .join('；')}
        />
      ) : null}

      {error !== null ? (
        <Alert
          type="error"
          showIcon
          message={error}
          style={{ marginTop: 12 }}
          data-testid="transform-error"
        />
      ) : null}

      {result !== null ? (
        <Alert
          type="success"
          showIcon
          message={result.text}
          description={
            <Space wrap size={12}>
              {resultTables.map((table) => (
                <span key={table.name}>
                  {table.name}: {table.rows} 行 × {table.columns} 列
                </span>
              ))}
            </Space>
          }
          style={{ marginTop: 12 }}
          data-testid="transform-result"
        />
      ) : null}

      <Modal
        open={builtinOpen}
        title={builtinEditId === null ? '添加内置脚本' : '编辑内置脚本'}
        onCancel={() => setBuiltinOpen(false)}
        onOk={commitBuiltin}
        okText={builtinEditId === null ? '添加' : '保存'}
        cancelText="取消"
        okButtonProps={{
          'data-testid': 'builtin-step-ok',
          disabled: builtinItem === null || builtinMissing.length > 0,
        }}
        cancelButtonProps={{ 'data-testid': 'builtin-step-cancel' }}
        width={920}
        destroyOnHidden
      >
        <Input
          allowClear
          prefix={<SearchOutlined />}
          value={builtinSearch}
          onChange={(event) => setBuiltinSearch(event.target.value)}
          placeholder="搜索流程名称、说明、分类或子类别"
          style={{ marginBottom: 12 }}
          data-testid="builtin-search"
        />
        <div className="builtin-picker" data-testid="builtin-flow-modal">
          <aside className="builtin-picker-sidebar">
            {builtinSearch.trim().length > 0 ? (
              <>
                <div className="builtin-picker-head">
                  <Text strong>搜索结果</Text>
                  <Tag>{searchResults.length}</Tag>
                </div>
                {searchResults.map((item) => libraryEntry(item, true))}
                {searchResults.length === 0 ? (
                  <Empty
                    image={Empty.PRESENTED_IMAGE_SIMPLE}
                    description="没有匹配的流程"
                  />
                ) : null}
              </>
            ) : builtinCategory === null ? (
              <>
                <div className="builtin-picker-head">
                  <Text strong>脚本分类</Text>
                </div>
                {categoryList.map((category) => {
                  const count = library.filter((item) => item.category === category.key).length;
                  return (
                    <button
                      type="button"
                      key={category.key}
                      className="builtin-picker-entry"
                      onClick={() => chooseBuiltinCategory(category.key)}
                      data-testid={`builtin-category-${category.key}`}
                    >
                      <FolderOutlined />
                      <span>{category.label}</span>
                      <Tag>{count}</Tag>
                    </button>
                  );
                })}
              </>
            ) : (
              <>
                <div className="builtin-picker-head">
                  <Button
                    type="link"
                    size="small"
                    icon={<ArrowLeftOutlined />}
                    onClick={() => {
                      if (builtinSubcategory !== null && subcategoryList.length > 0) {
                        setBuiltinSubcategory(null);
                        setBuiltinItem(null);
                        return;
                      }
                      setBuiltinCategory(null);
                      setBuiltinSubcategory(null);
                      setBuiltinItem(null);
                    }}
                    data-testid={builtinSubcategory === null ? 'builtin-back' : 'builtin-back-subcategory'}
                  >
                    {builtinSubcategory === null ? '全部分类' : '返回子分类'}
                  </Button>
                  <Text strong>
                    {categoryList.find((category) => category.key === builtinCategory)?.label ??
                      builtinCategory}
                    {builtinSubcategory === null
                      ? ''
                      : ` / ${
                          subcategoryList.find((entry) => entry.key === builtinSubcategory)?.label ??
                          builtinSubcategory
                        }`}
                  </Text>
                </div>
                {subcategoryList.length > 0 && builtinSubcategory === null ? (
                  <>
                    <div className="builtin-picker-head">
                      <Text strong>子分类</Text>
                    </div>
                    {subcategoryList.map((subcategory) => {
                      const known = new Set(
                        subcategoryList
                          .filter((entry) => entry.key !== '__other__')
                          .map((entry) => entry.key),
                      );
                      const count = library.filter(
                        (item) =>
                          item.category === builtinCategory &&
                          (subcategory.key === '__other__'
                            ? !item.subcategory || !known.has(item.subcategory)
                            : item.subcategory === subcategory.key),
                      ).length;
                      return (
                        <button
                          type="button"
                          key={subcategory.key}
                          className="builtin-picker-entry"
                          onClick={() => {
                            setBuiltinSubcategory(subcategory.key);
                            setBuiltinItem(null);
                          }}
                          data-testid={`builtin-subcategory-${subcategory.key}`}
                        >
                          <FolderOutlined />
                          <span>{subcategory.label}</span>
                          <Tag>{count}</Tag>
                        </button>
                      );
                    })}
                  </>
                ) : (
                  visibleItems.map((item) => libraryEntry(item, false))
                )}
              </>
            )}
          </aside>
          <section className="builtin-picker-detail">
            {builtinItem === null ? (
              <Empty
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                description="选择左侧分类，再选择一个脚本"
              />
            ) : (
              <>
                <Space size={8} wrap>
                  <Text strong>{builtinItem.title}</Text>
                  <Tag color={builtinItem.kind === 'pandas' ? 'geekblue' : 'blue'}>
                    {KIND_LABELS[builtinItem.kind]}
                  </Tag>
                </Space>
                <Paragraph type="secondary" style={{ fontSize: 12.5, marginTop: 8 }}>
                  {builtinItem.summary}
                </Paragraph>
                {builtinItem.signature ? (
                  <pre className="editor-code">{builtinItem.signature}</pre>
                ) : null}
                {builtinItem.name === 'split' ? (
                  <SplitParamsEditor
                    value={builtinValues.split}
                    test={builtinValues.test !== false}
                    columns={columns}
                    datasetColumns={datasetColumns}
                    onChange={(document) =>
                      setBuiltinValues((previous) => ({ ...previous, split: document }))
                    }
                    onTestChange={(next) =>
                      setBuiltinValues((previous) => ({ ...previous, test: next }))
                    }
                  />
                ) : (
                  <ParamFields
                    key={builtinItem.key}
                    specs={builtinItem.params}
                    values={builtinValues}
                    onChange={setBuiltinValues}
                    suggestions={columnNames}
                  />
                )}
                {builtinMissing.length > 0 ? (
                  <Text type="danger" style={{ fontSize: 12 }}>
                    还需要：{builtinMissing.join('、')}
                  </Text>
                ) : null}
              </>
            )}
          </section>
        </div>
      </Modal>

      <Modal
        open={scriptOpen}
        title={scriptEditId === null ? '添加自定义脚本' : '编辑自定义脚本'}
        onCancel={() => setScriptOpen(false)}
        onOk={commitScript}
        okText={scriptEditId === null ? '添加' : '保存'}
        cancelText="取消"
        okButtonProps={{ 'data-testid': 'script-step-ok' }}
        cancelButtonProps={{ 'data-testid': 'script-step-cancel' }}
        width={880}
        destroyOnHidden
      >
        <Paragraph type="secondary" style={{ fontSize: 12.5 }}>
          契约：<code>def run(ctx, df) -&gt; DataFrame</code>；<code>pd</code> / <code>np</code> 已注入，
          不能写 <code>import</code>。参数、状态与日志分别通过 <code>ctx.param</code>、
          <code>ctx.state</code>、<code>ctx.log</code> 使用。
        </Paragraph>
        <div className="form-row">
          <label htmlFor="script-name">脚本名</label>
          <div>
            <Input
              id="script-name"
              value={scriptName}
              onChange={(event) => setScriptName(event.target.value)}
              data-testid="script-name"
            />
          </div>
        </div>
        <div className="form-row">
          <label htmlFor="script-source">Python 源码</label>
          <div>
            <CodeEditor
              id="script-source"
              value={scriptSource}
              onChange={setScriptSource}
              height={340}
            />
          </div>
        </div>
        <div className="form-row">
          <label htmlFor="script-split">切分脚本</label>
          <div>
            <Switch
              id="script-split"
              checked={scriptSplit}
              onChange={setScriptSplit}
              data-testid="script-split"
            />
            <span className="hint" style={{ marginLeft: 8 }}>
              打开后该脚本在表格中突出显示，并作为流程的切分脚本标记。
            </span>
          </div>
        </div>
      </Modal>

      <Modal
        open={previewOpen}
        title="预览结构"
        footer={null}
        onCancel={() => setPreviewOpen(false)}
        width={980}
      >
        <div data-testid="structure-modal">
          <Text strong>最终结构（完成全部预处理项后）</Text>
          <Paragraph type="secondary" style={{ fontSize: 12.5, marginTop: 4 }}>
            {source ?? '未选择文件'} · 输出表与列均已落盘
          </Paragraph>
          {structureError !== null ? (
            <Alert
              type="error"
              showIcon
              message="读取最终结构失败"
              description={structureError}
            />
          ) : (
            <>
              <Table
                size="small"
                rowKey="table"
                loading={structureLoading}
                pagination={false}
                dataSource={structureTableRows}
                locale={{ emptyText: '完成预处理后这里会显示最终结构' }}
                columns={[
                  { title: '表', dataIndex: 'table', width: 100 },
                  { title: '行数', dataIndex: 'rows', width: 90 },
                  { title: '列数', dataIndex: 'count', width: 90 },
                  { title: '列名', dataIndex: 'names' },
                ]}
              />
              {structureRows.length > 0 ? (
                <>
                  <Text strong style={{ display: 'block', marginTop: 20 }}>
                    列结构
                  </Text>
                  <Table
                    size="small"
                    rowKey={(row) => `${row.table}-${row.name}`}
                    pagination={false}
                    style={{ marginTop: 8 }}
                    dataSource={structureRows}
                    columns={[
                      { title: '表', dataIndex: 'table', width: 100 },
                      { title: '列名', dataIndex: 'name' },
                      { title: '类型', dataIndex: 'kind', width: 120 },
                    ]}
                  />
                </>
              ) : null}
            </>
          )}
        </div>
      </Modal>

      <AiConfigModal
        open={aiOpen}
        mode="preprocess"
        workspace={workspace}
        context={context}
        settings={settings}
        catalog={null}
        searchCatalog={null}
        stepCatalog={catalog}
        currentPreprocess={{
          source: source ?? '',
          label,
          steps: chainToSettings(chain),
        }}
        dataFiles={files}
        columnsBySource={source === undefined ? {} : { [source]: columnNames }}
        openLlmSettings={openLlmSettings}
        onClose={() => setAiOpen(false)}
        onApply={applyAiConfig}
      />
    </>
  );
}
