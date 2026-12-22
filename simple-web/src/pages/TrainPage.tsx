import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  App,
  Button,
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
import type { AlgorithmCatalog, AlgorithmCatalogEntry, JsonValue, TrainResult } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import { formatMetric, summarizeParams } from '../lib/format';
import ParamFields, {
  compactParameters,
  defaultsFor,
  type ParameterValues,
} from '../components/ParamFields';
import AiConfigModal from '../components/AiConfigModal';
import StopTaskButton from '../components/StopTaskButton';
import type { TrainConfig } from '../llm/page-config';

const { Text } = Typography;

interface TrainEntry {
  id: string;
  library: string;
  algorithm: string;
  params: ParameterValues;
}

let counter = 0;
const nextId = () => {
  counter += 1;
  return `algo-${counter}`;
};

export default function TrainPage() {
  const { workspace, context, reload, settings, persist, openLlmSettings } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();

  const [catalog, setCatalog] = useState<AlgorithmCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [entries, setEntries] = useState<TrainEntry[]>(() =>
    settings.train.algorithms.map((entry) => ({
      id: nextId(),
      library: entry.library,
      algorithm: entry.algorithm,
      params: { ...entry.params },
    })),
  );
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<TrainResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [open, setOpen] = useState(false);
  const [aiOpen, setAiOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [library, setLibrary] = useState('sklearn');
  const [algorithm, setAlgorithm] = useState<string | undefined>();
  const [values, setValues] = useState<ParameterValues>({});

  useEffect(() => {
    const load = async () => {
      try {
        const document = await client.commands.train({ workspace, action: 'catalog' });
        setCatalog(document as unknown as AlgorithmCatalog);
      } catch (failure) {
        setCatalogError(describeError(failure));
      }
    };
    void load();
  }, [client, workspace]);

  // Persist the chosen algorithms so reopening the workspace restores them.
  const saveEntries = useRef<() => void>(() => {});
  saveEntries.current = () => {
    void persist((current) => ({
      ...current,
      train: {
        algorithms: entries.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          params: { ...entry.params },
        })),
      },
    })).catch((failure) => setError(describeError(failure)));
  };
  useEffect(() => {
    const timer = window.setTimeout(() => saveEntries.current(), 600);
    return () => window.clearTimeout(timer);
  }, [entries, persist]);
  // Leaving the page before the debounce fires must not lose the edit.
  useEffect(() => () => saveEntries.current(), []);

  const index = useMemo(() => {
    const map = new Map<string, AlgorithmCatalogEntry>();
    for (const entry of catalog?.combinations ?? []) {
      map.set(`${entry.library}/${entry.algorithm}`, entry);
    }
    return map;
  }, [catalog]);

  // A host may ship without a library, so only libraries that actually list
  // algorithms are offered.
  const libraries = (catalog?.libraries ?? []).filter((entry) => entry.algorithms.length > 0);
  const algorithmsOf = (name: string) =>
    libraries.find((entry) => entry.name === name)?.algorithms ?? [];

  const specsOf = (lib: string, algo: string | undefined) => {
    if (algo === undefined) {
      return [];
    }
    return index.get(`${lib}/${algo}`)?.params ?? [];
  };

  const openAdd = () => {
    setEditingId(null);
    const firstLibrary = libraries[0]?.name ?? 'sklearn';
    const firstAlgorithm = algorithmsOf(firstLibrary)[0];
    setLibrary(firstLibrary);
    setAlgorithm(firstAlgorithm);
    setValues(defaultsFor(specsOf(firstLibrary, firstAlgorithm)));
    setOpen(true);
  };

  const openEdit = (entry: TrainEntry) => {
    setEditingId(entry.id);
    setLibrary(entry.library);
    setAlgorithm(entry.algorithm);
    setValues({ ...defaultsFor(specsOf(entry.library, entry.algorithm)), ...entry.params });
    setOpen(true);
  };

  const commit = () => {
    if (algorithm === undefined) {
      message.error('先选择一个算法');
      return;
    }
    const params = compactParameters(specsOf(library, algorithm), values);
    if (editingId !== null) {
      setEntries((previous) =>
        previous.map((entry) =>
          entry.id === editingId ? { ...entry, library, algorithm, params } : entry,
        ),
      );
    } else {
      setEntries((previous) => [...previous, { id: nextId(), library, algorithm, params }]);
    }
    setOpen(false);
  };

  const applyAiConfig = async (config: TrainConfig) => {
    const next: TrainEntry[] = config.algorithms.map((entry) => ({
      id: nextId(),
      library: entry.library,
      algorithm: entry.algorithm,
      params: { ...entry.params },
    }));
    await persist((current) => ({
      ...current,
      train: {
        algorithms: next.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          params: { ...entry.params },
        })),
      },
    }));
    setEntries(next);
  };

  const run = useCallback(async () => {
    setError(null);
    setResult(null);
    setRunning(true);
    try {
      const payload = (await client.commands.train({
        workspace,
        algorithms: entries.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          params: entry.params as unknown as Record<string, JsonValue>,
        })),
      })) as unknown as TrainResult;
      setResult(payload);
      message.success(`训练完成：${payload.models.length} 个模型`);
      await reload();
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setRunning(false);
    }
  }, [client, workspace, entries, message, reload]);

  return (
    <>
<div className="toolbar">
        <Button icon={<PlusOutlined />} onClick={openAdd} disabled={catalog === null} data-testid="add-algorithm">
          添加算法
        </Button>
        <Button
          icon={<RobotOutlined />}
          onClick={() => setAiOpen(true)}
          disabled={catalog === null}
          data-testid="ai-config-open"
        >
          AI 配置
        </Button>
        <span style={{ flex: 1 }} />
        <Button
          type="primary"
          icon={<PlayCircleOutlined />}
          loading={running}
          disabled={entries.length === 0}
          onClick={() => void run()}
          data-testid="train-run"
        >
          开始训练
        </Button>
        <StopTaskButton workspace={workspace} operation="train" testId="train-stop" />
      </div>

      {catalogError !== null ? (
        <Alert type="error" showIcon message="读取算法目录失败" description={catalogError} />
      ) : null}

      {entries.length === 0 ? (
        <div className="chain-empty">还没有算法。添加后可以编辑参数或删除。</div>
      ) : (
        entries.map((entry, position) => (
          <div
            className="chain-row"
            key={entry.id}
            style={{ gridTemplateColumns: '44px 84px 1fr minmax(160px, 1.6fr) 96px' }}
            data-testid={`algorithm-row-${position}`}
          >
            <span className="idx">{position + 1}</span>
            <Tag color="geekblue">{entry.library}</Tag>
            <span style={{ fontWeight: 500 }}>{entry.algorithm}</span>
            <span className="mono" style={{ color: '#6b7280', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {summarizeParams(entry.params)}
            </span>
            <Space size={2}>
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
        ))
      )}

      {error !== null ? (
        <Alert type="error" showIcon message={error} style={{ marginTop: 12 }} data-testid="train-error" />
      ) : null}

      {result !== null ? (
        <div style={{ marginTop: 16 }}>
          <Alert
            type="success"
            showIcon
            message={result.text}
            style={{ marginBottom: 12 }}
            data-testid="train-result"
          />
          <Table
            size="small"
            rowKey="hash"
            pagination={false}
            dataSource={result.models}
            columns={[
              { title: '算法', dataIndex: 'algorithm' },
              { title: '库', dataIndex: 'library', width: 100, render: (value: string) => <Tag>{value}</Tag> },
              {
                title: '验证集 balanced_accuracy',
                width: 210,
                render: (_, model) => formatMetric(model.metrics.verify?.balanced_accuracy),
              },
              {
                title: '哈希',
                dataIndex: 'hash',
                width: 120,
                render: (value: string) => <span className="mono-cell">{value.slice(0, 10)}…</span>,
              },
            ]}
          />
          <Text type="secondary" style={{ fontSize: 12 }}>
            结果页会把训练/验证/测试三份指标放在一起对比。
          </Text>
        </div>
      ) : null}

      <Modal
        open={open}
        title={editingId === null ? '添加算法' : '编辑算法参数'}
        onCancel={() => setOpen(false)}
        onOk={commit}
        okText={editingId === null ? '添加' : '保存'}
        cancelText="取消"
        okButtonProps={{ 'data-testid': 'algorithm-ok' }}
        cancelButtonProps={{ 'data-testid': 'algorithm-cancel' }}
        width={640}
        destroyOnHidden
      >
        <div className="form-row">
          <label htmlFor="train-library">库</label>
          <Select
            id="train-library"
            style={{ width: '100%' }}
            value={library}
            onChange={(value) => {
              setLibrary(value);
              const nextAlgorithm = algorithmsOf(value)[0];
              setAlgorithm(nextAlgorithm);
              setValues(defaultsFor(specsOf(value, nextAlgorithm)));
            }}
            options={libraries.map((entry) => ({ value: entry.name, label: entry.name }))}
            showSearch
            optionFilterProp="label"
            data-testid="train-library"
          />
        </div>
        <div className="form-row">
          <label htmlFor="train-algorithm">算法</label>
          <div>
            <Select
              id="train-algorithm"
              style={{ width: '100%' }}
              value={algorithm}
              onChange={(value) => {
                setAlgorithm(value);
                setValues(defaultsFor(specsOf(library, value)));
              }}
              options={algorithmsOf(library).map((name) => ({ value: name, label: name }))}
              showSearch
              optionFilterProp="label"
              data-testid="train-algorithm"
            />
            <div className="hint" style={{ marginTop: 2 }}>
              {algorithm === undefined ? '' : index.get(`${library}/${algorithm}`)?.summary ?? ''}
            </div>
          </div>
        </div>
        <ParamFields
          specs={specsOf(library, algorithm)}
          values={values}
          onChange={setValues}
        />
      </Modal>

      <AiConfigModal
        open={aiOpen}
        mode="train"
        workspace={workspace}
        context={context}
        settings={settings}
        catalog={catalog}
        searchCatalog={null}
        currentTrain={entries.map((entry) => ({
          library: entry.library,
          algorithm: entry.algorithm,
          params: entry.params as Record<string, unknown>,
        }))}
        openLlmSettings={openLlmSettings}
        onClose={() => setAiOpen(false)}
        onApply={applyAiConfig}
      />
    </>
  );
}
