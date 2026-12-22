import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  App,
  Button,
  Card,
  InputNumber,
  Modal,
  Select,
  Space,
  Table,
  Tag,
  Typography,
} from 'antd';
import {
  DeleteOutlined,
  EditOutlined,
  PlayCircleOutlined,
  PlusOutlined,
  RobotOutlined,
} from '@ant-design/icons';
import type {
  AlgorithmCatalog,
  AlgorithmCatalogEntry,
  HyperSearchCatalog,
  HyperSearchResult,
  SearchSpace,
} from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import { formatMetric, renderValue, summarizeParams } from '../lib/format';
import SpaceEditor from '../components/SpaceEditor';
import AiConfigModal from '../components/AiConfigModal';
import StopTaskButton from '../components/StopTaskButton';
import type { SearchConfig } from '../llm/page-config';

const { Text } = Typography;

interface SearchEntry {
  id: string;
  library: string;
  algorithm: string;
  space: SearchSpace;
  trials: number;
}

type RunState = 'pending' | 'running' | 'done' | 'failed';

interface RunProgress {
  id: string;
  label: string;
  state: RunState;
  detail?: string;
}

let counter = 0;
const nextId = () => {
  counter += 1;
  return `search-${counter}`;
};

export default function SearchPage() {
  const { workspace, context, settings, save, persist, reload, openLlmSettings } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();

  const [catalog, setCatalog] = useState<AlgorithmCatalog | null>(null);
  const [searchCatalog, setSearchCatalog] = useState<HyperSearchCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [entries, setEntries] = useState<SearchEntry[]>(() =>
    settings.search.algorithms.map((entry) => ({
      id: nextId(),
      library: entry.library,
      algorithm: entry.algorithm,
      space: entry.space,
      trials: entry.trials ?? settings.search.trials,
    })),
  );
  const [strategy, setStrategy] = useState(settings.search.strategy);
  const [defaultTrials, setDefaultTrials] = useState(settings.search.trials);
  const [metric, setMetric] = useState(settings.search.metric);
  const [seed, setSeed] = useState(settings.search.seed);
  const [timeLimit, setTimeLimit] = useState(settings.search.time_limit_seconds);

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<RunProgress[]>([]);
  const [results, setResults] = useState<HyperSearchResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  const [open, setOpen] = useState(false);
  const [aiOpen, setAiOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [library, setLibrary] = useState('sklearn');
  const [algorithm, setAlgorithm] = useState<string | undefined>();
  const [space, setSpace] = useState<SearchSpace>({});

  useEffect(() => {
    const load = async () => {
      try {
        const [trainCatalog, hyperCatalog] = await Promise.all([
          client.commands.train({ workspace, action: 'catalog' }),
          client.commands.hyperSearch({ workspace, action: 'catalog' }),
        ]);
        setCatalog(trainCatalog as unknown as AlgorithmCatalog);
        setSearchCatalog(hyperCatalog as unknown as HyperSearchCatalog);
      } catch (failure) {
        setCatalogError(describeError(failure));
      }
    };
    void load();
  }, [client, workspace]);

  // Save the plan as it is edited, so reopening the page restores it.
  const savePlan = useRef<() => void>(() => {});
  savePlan.current = () => {
    void persist((current) => ({
      ...current,
      search: {
        ...current.search,
        algorithms: entries.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          space: entry.space,
          trials: entry.trials,
        })),
        strategy,
        trials: defaultTrials,
        metric,
        seed,
        time_limit_seconds: timeLimit,
      },
    })).catch((failure) => setError(describeError(failure)));
  };
  useEffect(() => {
    const timer = window.setTimeout(() => savePlan.current(), 600);
    return () => window.clearTimeout(timer);
  }, [entries, strategy, defaultTrials, metric, seed, timeLimit, persist]);
  // Leaving the page before the debounce fires must not lose the edit.
  useEffect(() => () => savePlan.current(), []);

  const index = useMemo(() => {
    const map = new Map<string, AlgorithmCatalogEntry>();
    for (const entry of catalog?.combinations ?? []) {
      map.set(`${entry.library}/${entry.algorithm}`, entry);
    }
    return map;
  }, [catalog]);

  const libraries = (catalog?.libraries ?? []).filter((entry) => entry.algorithms.length > 0);
  const algorithmsOf = (name: string) => libraries.find((entry) => entry.name === name)?.algorithms ?? [];
  const specsOf = (lib: string, algo: string | undefined) =>
    algo === undefined ? [] : index.get(`${lib}/${algo}`)?.params ?? [];

  const openAdd = () => {
    setEditingId(null);
    const firstLibrary = libraries[0]?.name ?? 'sklearn';
    const firstAlgorithm = algorithmsOf(firstLibrary)[0];
    setLibrary(firstLibrary);
    setAlgorithm(firstAlgorithm);
    setSpace({});
    setOpen(true);
  };

  const openEdit = (entry: SearchEntry) => {
    setEditingId(entry.id);
    setLibrary(entry.library);
    setAlgorithm(entry.algorithm);
    setSpace(entry.space);
    setOpen(true);
  };

  const commit = () => {
    if (algorithm === undefined) {
      message.error('先选择一个算法');
      return;
    }
    if (editingId !== null) {
      setEntries((previous) =>
        previous.map((entry) =>
          entry.id === editingId ? { ...entry, library, algorithm, space } : entry,
        ),
      );
    } else {
      setEntries((previous) => [
        ...previous,
        { id: nextId(), library, algorithm, space, trials: defaultTrials },
      ]);
    }
    setOpen(false);
  };

  const applyAiConfig = async (config: SearchConfig) => {
    const next: SearchEntry[] = config.algorithms.map((entry) => ({
      id: nextId(),
      library: entry.library,
      algorithm: entry.algorithm,
      space: entry.space,
      trials: entry.trials,
    }));
    await persist((current) => ({
      ...current,
      search: {
        ...current.search,
        algorithms: next.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          space: entry.space,
          trials: entry.trials,
        })),
        strategy: config.strategy,
        trials: config.trials,
        metric: config.metric,
        seed: config.seed,
        time_limit_seconds: config.time_limit_seconds,
      },
    }));
    setEntries(next);
    setStrategy(config.strategy);
    setDefaultTrials(config.trials);
    setMetric(config.metric);
    setSeed(config.seed);
    setTimeLimit(config.time_limit_seconds);
  };

  const start = async () => {
    setError(null);
    setResults([]);
    if (entries.length === 0) {
      setError('先添加至少一个要搜索的算法');
      return;
    }
    if (entries.some((entry) => entry.trials < 1)) {
      setError('每个算法的 trials 必须是正整数');
      return;
    }
    setRunning(true);
    const initial: RunProgress[] = entries.map((entry) => ({
      id: entry.id,
      label: `${entry.library}/${entry.algorithm}`,
      state: 'pending',
    }));
    setProgress(initial);
    try {
      await save((current) => ({
        ...current,
        search: {
          enabled: true,
          algorithms: entries.map((entry) => ({
            library: entry.library,
            algorithm: entry.algorithm,
            space: entry.space,
            trials: entry.trials,
          })),
          strategy,
          trials: defaultTrials,
          metric,
          seed,
          time_limit_seconds: timeLimit,
        },
      }));
    } catch (failure) {
      setRunning(false);
      setError(`保存搜索配置失败：${describeError(failure)}`);
      return;
    }

    const collected: HyperSearchResult[] = [];
    for (const entry of entries) {
      const label = `${entry.library}/${entry.algorithm}`;
      setProgress((previous) =>
        previous.map((item) => (item.id === entry.id ? { ...item, state: 'running' } : item)),
      );
      try {
        const result = (await client.commands.hyperSearch({
          workspace,
          library: entry.library,
          algorithm: entry.algorithm,
          strategy,
          trials: entry.trials,
          metric,
          seed,
          time_limit_seconds: timeLimit,
          space: entry.space,
        })) as unknown as HyperSearchResult;
        collected.push(result);
        setResults([...collected]);
        setProgress((previous) =>
          previous.map((item) =>
            item.id === entry.id
              ? { ...item, state: 'done', detail: `最佳得分 ${formatMetric(result.best.score, 4)}` }
              : item,
          ),
        );
      } catch (failure) {
        const detail = describeError(failure);
        setProgress((previous) =>
          previous.map((item) =>
            item.id === entry.id ? { ...item, state: 'failed', detail } : item,
          ),
        );
        setError(`${label} 搜索失败：${detail}`);
        break;
      }
    }
    setRunning(false);
    await reload();
  };

  return (
    <>
<div className="toolbar">
        <span className="hint">策略</span>
        <Select
          value={strategy}
          onChange={setStrategy}
          style={{ width: 180 }}
          options={(searchCatalog?.strategies ?? [strategy]).map((name) => ({ value: name, label: name }))}
          data-testid="search-strategy"
        />
        <span className="hint">指标</span>
        <Select
          value={metric}
          onChange={setMetric}
          style={{ width: 190 }}
          options={(catalog?.metrics ?? [metric]).map((name) => ({ value: name, label: name }))}
          data-testid="search-metric"
        />
        <span className="hint">每个算法的 trials 在下方行内设置</span>
        <span className="hint">种子</span>
        <InputNumber
          min={0}
          value={seed}
          onChange={(value) => setSeed(value ?? 0)}
          style={{ width: 80 }}
        />
        <span className="hint">时限(秒)</span>
        <InputNumber
          min={0}
          value={timeLimit}
          onChange={(value) => setTimeLimit(value ?? 0)}
          style={{ width: 90 }}
        />
        <span style={{ flex: 1 }} />
        <Button
          icon={<RobotOutlined />}
          onClick={() => setAiOpen(true)}
          disabled={catalog === null || searchCatalog === null}
          data-testid="ai-config-open"
        >
          AI 配置
        </Button>
        <Button
          type="primary"
          icon={<PlayCircleOutlined />}
          loading={running}
          onClick={() => void start()}
          data-testid="search-start"
        >
          开始搜索
        </Button>
        <StopTaskButton
          workspace={workspace}
          operation="hyper-search"
          testId="search-stop"
        />
      </div>

      {catalogError !== null ? (
        <Alert type="error" showIcon message="读取目录失败" description={catalogError} style={{ marginBottom: 12 }} />
      ) : null}
      {error !== null ? (
        <Alert type="error" showIcon message={error} style={{ marginBottom: 12 }} data-testid="search-error" />
      ) : null}

      <div style={{ display: 'flex', alignItems: 'center', marginBottom: 8 }}>
        <Text strong>算法与搜索空间</Text>
        <span style={{ flex: 1 }} />
        <Button size="small" icon={<PlusOutlined />} onClick={openAdd} data-testid="add-search-algorithm">
          添加算法
        </Button>
      </div>

      {entries.length === 0 ? (
        <div className="chain-empty">还没有算法。添加后为每个算法勾选要搜索的参数。</div>
      ) : (
        entries.map((entry, position) => {
          const included = Object.keys(entry.space);
          const status = progress.find((item) => item.id === entry.id);
          return (
            <div
              className="chain-row"
              key={entry.id}
              style={{ gridTemplateColumns: '44px 84px 1fr minmax(180px, 1.8fr) 90px 120px' }}
              data-testid={`search-row-${position}`}
            >
              <span className="idx">{position + 1}</span>
              <Tag color="geekblue">{entry.library}</Tag>
              <span style={{ fontWeight: 500 }}>{entry.algorithm}</span>
              <span className="mono" style={{ color: '#6b7280', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {included.length === 0
                  ? '自动空间（服务端推导）'
                  : included
                      .map((name) => {
                        const dimension = entry.space[name];
                        if (Array.isArray((dimension as { choices?: unknown[] }).choices)) {
                          return `${name}∈{${((dimension as { choices: unknown[] }).choices ?? [])
                            .map(renderValue)
                            .join('|')}}`;
                        }
                        const numeric = dimension as { min?: number; max?: number };
                        return `${name}∈[${renderValue(numeric.min)},${renderValue(numeric.max)}]`;
                      })
                      .join('  ')}
              </span>
              <InputNumber
                min={1}
                max={1000}
                value={entry.trials}
                style={{ width: 80 }}
                aria-label={`${entry.algorithm} trials`}
                data-testid={`search-trials-${position}`}
                onChange={(value) =>
                  setEntries((previous) =>
                    previous.map((item) =>
                      item.id === entry.id
                        ? { ...item, trials: typeof value === 'number' ? value : 1 }
                        : item,
                    ),
                  )
                }
              />
              <Space size={2}>
                {status === undefined ? null : (
                  <Tag color={status.state === 'done' ? 'green' : status.state === 'failed' ? 'red' : 'blue'}>
                    {status.state === 'running' ? '搜索中' : status.state === 'done' ? '完成' : status.state === 'failed' ? '失败' : '等待'}
                  </Tag>
                )}
                <Button
                  type="text"
                  size="small"
                  icon={<EditOutlined />}
                  aria-label={`编辑 ${entry.algorithm}`}
                  onClick={() => openEdit(entry)}
                />
                <Button
                  type="text"
                  size="small"
                  danger
                  icon={<DeleteOutlined />}
                  aria-label={`删除 ${entry.algorithm}`}
                  onClick={() => setEntries((previous) => previous.filter((item) => item.id !== entry.id))}
                />
              </Space>
            </div>
          );
        })
      )}

      {progress.some((item) => item.state === 'failed' && item.detail) ? (
        <Alert
          type="warning"
          showIcon
          style={{ marginTop: 12 }}
          message="部分算法没有完成"
          description={
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {progress
                .filter((item) => item.state === 'failed')
                .map((item) => (
                  <li key={item.id}>
                    <span className="mono">{item.label}</span>：{item.detail}
                  </li>
                ))}
            </ul>
          }
        />
      ) : null}

      {results.length > 0 ? (
        <div style={{ marginTop: 16 }}>
          <Text strong>搜索结果</Text>
          {results.map((result) => (
            <Card
              key={`${result.model.library}/${result.model.algorithm}`}
              size="small"
              style={{ marginTop: 10 }}
              title={`${result.model.library}/${result.model.algorithm}`}
              extra={<Tag color="blue">{result.strategy}</Tag>}
              data-testid="search-result-card"
            >
              <Space size={24} wrap style={{ marginBottom: 8 }}>
                <span>
                  <Text type="secondary">最佳 trial：</Text>
                  <Text strong>#{result.best.trial}</Text>
                </span>
                <span>
                  <Text type="secondary">
                    {result.metric}：
                  </Text>
                  <Text strong>{formatMetric(result.best.score)}</Text>
                </span>
                <span>
                  <Text type="secondary">验证集 balanced_accuracy：</Text>
                  <Text strong>{formatMetric(result.model.metrics.verify?.balanced_accuracy)}</Text>
                </span>
                <span className="mono">
                  {result.model.hash.slice(0, 12)}…
                </span>
              </Space>
              <div className="mono" style={{ color: '#4b5563', marginBottom: 8 }}>
                参数：{summarizeParams(result.best.params)}
              </div>
              <Table
                size="small"
                rowKey="trial"
                pagination={false}
                scroll={{ y: 180 }}
                dataSource={result.history ?? []}
                columns={[
                  { title: 'trial', dataIndex: 'trial', width: 70 },
                  {
                    title: '得分',
                    dataIndex: 'score',
                    width: 100,
                    render: (value: number | null) => formatMetric(value),
                  },
                  {
                    title: '参数',
                    dataIndex: 'params',
                    render: (value: Record<string, unknown>) => (
                      <span className="mono">{summarizeParams(value)}</span>
                    ),
                  },
                  {
                    title: '错误',
                    dataIndex: 'error',
                    render: (value: string | null) =>
                      value === null || value === '' ? '—' : <Text type="danger">{value}</Text>,
                  },
                ]}
              />
            </Card>
          ))}
        </div>
      ) : null}

      <Modal
        open={open}
        title={editingId === null ? '添加搜索算法' : '编辑搜索空间'}
        onCancel={() => setOpen(false)}
        onOk={commit}
        okText={editingId === null ? '添加' : '保存'}
        cancelText="取消"
        okButtonProps={{ 'data-testid': 'search-algorithm-ok' }}
        cancelButtonProps={{ 'data-testid': 'search-algorithm-cancel' }}
        width={760}
        destroyOnHidden
      >
        <div className="form-row">
          <label htmlFor="search-library">库</label>
          <Select
            id="search-library"
            style={{ width: '100%' }}
            value={library}
            onChange={(value) => {
              setLibrary(value);
              const nextAlgorithm = algorithmsOf(value)[0];
              setAlgorithm(nextAlgorithm);
              setSpace({});
            }}
            options={libraries.map((entry) => ({ value: entry.name, label: entry.name }))}
            showSearch
            optionFilterProp="label"
            data-testid="search-library"
          />
        </div>
        <div className="form-row">
          <label htmlFor="search-algorithm">算法</label>
          <Select
            id="search-algorithm"
            style={{ width: '100%' }}
            value={algorithm}
            onChange={(value) => {
              setAlgorithm(value);
              setSpace({});
            }}
            options={algorithmsOf(library).map((name) => ({ value: name, label: name }))}
            showSearch
            optionFilterProp="label"
            data-testid="search-algorithm"
          />
        </div>
        <div className="form-row">
          <label>搜索空间</label>
          <div>
            <SpaceEditor specs={specsOf(library, algorithm)} space={space} onChange={setSpace} />
            <div className="hint" style={{ marginTop: 6 }}>
              未勾选的参数由服务端按默认值推导；勾选后使用这里的区间或枚举。
            </div>
          </div>
        </div>
      </Modal>

      <AiConfigModal
        open={aiOpen}
        mode="search"
        workspace={workspace}
        context={context}
        settings={settings}
        catalog={catalog}
        searchCatalog={searchCatalog}
        currentSearch={{
          strategy,
          trials: defaultTrials,
          metric,
          seed,
          time_limit_seconds: timeLimit,
          algorithms: entries.map((entry) => ({
            library: entry.library,
            algorithm: entry.algorithm,
            space: entry.space,
            trials: entry.trials,
          })),
        }}
        openLlmSettings={openLlmSettings}
        onClose={() => setAiOpen(false)}
        onApply={applyAiConfig}
      />
    </>
  );
}
