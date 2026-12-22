import { useEffect, useRef, useState } from 'react';
import { Alert, App, Button, Input, Modal, Space, Spin, Typography } from 'antd';
import { SettingOutlined, ThunderboltOutlined } from '@ant-design/icons';
import {
  LlmError,
  chatCompletion,
  type AlgorithmCatalog,
  type HyperSearchCatalog,
  type StepCatalog,
  type WorkspaceContext,
} from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import type { SettingsDocument } from '../api/settings';
import { describeError } from '../api/errors';
import {
  buildPreprocessConfigMessages,
  buildSearchConfigMessages,
  buildTrainConfigMessages,
  parsePreprocessConfig,
  parseSearchConfig,
  parseTrainConfig,
  type CurrentPreprocess,
  type CurrentSearch,
  type CurrentTrain,
  type PreprocessConfig,
  type SearchConfig,
  type TrainConfig,
} from '../llm/page-config';
import {
  buildProjectSnapshot,
  type Anonymizer,
  type ProjectSnapshot,
} from '../llm/snapshot';
import {
  LLM_SETTINGS_EVENT,
  isLlmConfigured,
  loadLlmSettings,
} from '../llm/config';
import { emitLlmLog } from '../llm/log';

const { Text, Paragraph } = Typography;

interface CommonProps {
  open: boolean;
  workspace: string;
  context: WorkspaceContext | null;
  settings: SettingsDocument;
  catalog: AlgorithmCatalog | null;
  searchCatalog: HyperSearchCatalog | null;
  openLlmSettings(): void;
  onClose(): void;
}

type Props = CommonProps &
  (
    | {
        mode: 'train';
        currentTrain: CurrentTrain[];
        onApply(config: TrainConfig): void | Promise<void>;
      }
    | {
        mode: 'search';
        currentSearch: CurrentSearch;
        onApply(config: SearchConfig): void | Promise<void>;
      }
    | {
        mode: 'preprocess';
        stepCatalog: StepCatalog | null;
        currentPreprocess: CurrentPreprocess;
        dataFiles: string[];
        columnsBySource: Record<string, string[]>;
        onApply(config: PreprocessConfig): void | Promise<void>;
      }
  );

interface AppliedSummary {
  reasoning: string;
  warnings: string[];
  rejected: string[];
}

/**
 * The live chain is sent as tokens too. Step params are deliberately omitted:
 * they can contain expressions or raw category values, and the AI only needs
 * the step type/name to propose a complete replacement.
 */
function sanitizeCurrentPreprocess(
  current: CurrentPreprocess,
  anonymizer: Anonymizer,
): CurrentPreprocess {
  return {
    source: anonymizer.source(current.source),
    label: anonymizer.field(current.label),
    steps: current.steps.map((step) => ({
      kind: step.kind,
      type: step.kind === 'python' ? 'python' : step.type,
      name: step.kind === 'python' ? 'custom_script' : step.name,
      isSplit: step.isSplit,
    })),
  };
}

function resolvedValuesBySource(
  snapshot: ProjectSnapshot,
): Record<string, Record<string, string[]>> {
  const valuesBySource: Record<string, Record<string, string[]>> = {};
  for (const dataset of snapshot.project.datasets) {
    const sourceName = snapshot.anonymizer.resolve(dataset.id);
    if (typeof sourceName !== 'string' || sourceName.length === 0) {
      continue;
    }
    const byColumn: Record<string, string[]> = {};
    for (const column of dataset.columns) {
      const name = snapshot.anonymizer.resolve(column.field);
      if (typeof name !== 'string' || name.length === 0 || column.distinct_values === undefined) {
        continue;
      }
      byColumn[name] = column.distinct_values.map((value) => {
        const resolved = snapshot.anonymizer.resolve(value);
        return typeof resolved === 'string' ? resolved : value;
      });
    }
    valuesBySource[sourceName] = byColumn;
  }
  return valuesBySource;
}

function resolvedColumnsBySource(
  snapshot: ProjectSnapshot,
  initial: Record<string, string[]>,
): Record<string, string[]> {
  const columnsBySource = { ...initial };
  for (const dataset of snapshot.project.datasets) {
    const sourceName = snapshot.anonymizer.resolve(dataset.id);
    if (typeof sourceName !== 'string' || sourceName.length === 0) {
      continue;
    }
    // The snapshot truncates wide datasets for the prompt; never narrow the
    // full column list the page already knows about.
    const known = new Set(columnsBySource[sourceName] ?? []);
    for (const column of dataset.columns) {
      const name = snapshot.anonymizer.resolve(column.field);
      if (typeof name === 'string' && name.length > 0) {
        known.add(name);
      }
    }
    columnsBySource[sourceName] = [...known];
  }
  return columnsBySource;
}

/**
 * Ask the LLM for a complete configuration of the current page, then replace
 * exactly that page's settings.  The other settings keys are never touched.
 */
export default function AiConfigModal(props: Props) {
  const {
    open,
    mode,
    workspace,
    context,
    settings,
    catalog,
    searchCatalog,
    openLlmSettings,
    onClose,
  } = props;
  const client = useClient();
  const { message } = App.useApp();
  const pageLabel =
    mode === 'train' ? '训练配置' : mode === 'search' ? '搜索配置' : '预处理配置';
  const otherPageLabel =
    mode === 'preprocess'
      ? '训练、搜索、推理等其它页面'
      : '预处理、训练、搜索、推理等其它页面';

  const [instruction, setInstruction] = useState('');
  const [configured, setConfigured] = useState(() => isLlmConfigured(loadLlmSettings()));
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [applied, setApplied] = useState<AppliedSummary | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      controllerRef.current?.abort();
    },
    [],
  );

  useEffect(() => {
    const sync = () => setConfigured(isLlmConfigured(loadLlmSettings()));
    window.addEventListener(LLM_SETTINGS_EVENT, sync);
    window.addEventListener('storage', sync);
    return () => {
      window.removeEventListener(LLM_SETTINGS_EVENT, sync);
      window.removeEventListener('storage', sync);
    };
  }, []);

  useEffect(() => {
    if (open) {
      setError(null);
      setStatus('');
      setApplied(null);
      setConfigured(isLlmConfigured(loadLlmSettings()));
    }
  }, [open]);

  const generate = async () => {
    if (running) {
      return;
    }
    const config = loadLlmSettings();
    setConfigured(isLlmConfigured(config));
    setError(null);
    setApplied(null);
    if (!isLlmConfigured(config)) {
      emitLlmLog('warning', 'AI 配置：还没有配置大模型接口');
      setError('先点击右上角的“设置”，填写大模型接口地址和模型名。');
      return;
    }
    if (mode === 'preprocess') {
      if (props.stepCatalog === null) {
        setError('预处理目录还没有加载完成，稍后再试。');
        return;
      }
    } else if (catalog === null) {
      setError('算法目录还没有加载完成，稍后再试。');
      return;
    }
    if (mode === 'search' && searchCatalog === null) {
      setError('搜索目录还没有加载完成，稍后再试。');
      return;
    }
    setRunning(true);
    setStatus('整理并脱敏工作区信息');
    emitLlmLog('info', `AI 配置：开始收集工作区信息（目标：${pageLabel}）`);
    const controller = new AbortController();
    controllerRef.current = controller;
    try {
      const snapshot = await buildProjectSnapshot(
        client,
        workspace,
        context,
        settings,
        mode === 'preprocess' ? props.currentPreprocess.source : '',
      );
      if (controller.signal.aborted) {
        setError('已停止生成，当前页配置没有修改。');
        emitLlmLog('warning', 'AI 配置：已停止');
        return;
      }
      const columns = snapshot.project.splits.reduce(
        (total, split) => total + split.columns.length,
        0,
      );
      emitLlmLog(
        'info',
        `AI 配置：已脱敏，发送 ${snapshot.project.datasets.length} 个数据集、${columns} 个字段统计、${snapshot.project.models.length} 个历史模型`,
      );
      const sanitizedCurrent =
        mode === 'preprocess'
          ? sanitizeCurrentPreprocess(props.currentPreprocess, snapshot.anonymizer)
          : null;
      const columnsBySource =
        mode === 'preprocess'
          ? resolvedColumnsBySource(snapshot, props.columnsBySource)
          : {};
      const messages =
        mode === 'train'
          ? buildTrainConfigMessages(
              snapshot.project,
              catalog as AlgorithmCatalog,
              props.currentTrain,
              instruction.trim(),
            )
          : mode === 'search'
            ? buildSearchConfigMessages(
                snapshot.project,
                catalog as AlgorithmCatalog,
                searchCatalog,
                props.currentSearch,
                instruction.trim(),
              )
            : buildPreprocessConfigMessages(
                snapshot.project,
                props.stepCatalog as StepCatalog,
                sanitizedCurrent as CurrentPreprocess,
                instruction.trim(),
                props.columnsBySource[props.currentPreprocess.source] ?? [],
              );
      setStatus(`调用 ${config.model}`);
      const callbacks = {
        onStatus: (line: string) => {
          setStatus(line);
          emitLlmLog('info', `AI 配置：${line}`);
        },
        onText: (delta: string) => {
          emitLlmLog('progress', delta);
        },
      };
      const request = (maxTokens: number | undefined) =>
        chatCompletion(
          {
            baseUrl: config.baseUrl,
            model: config.model,
            apiKey: config.apiKey || undefined,
            temperature: config.temperature,
            maxTokens,
            reasoningEffort: config.reasoningEffort,
          },
          messages,
          { signal: controller.signal, callbacks },
        );
      let text = await request(config.maxTokens ?? undefined);
      if (!controller.signal.aborted && text.trim().length === 0) {
        // Reasoning models can spend the whole output budget on hidden
        // reasoning and leave `content` empty. One retry with a larger budget
        // is cheaper than making the user guess what happened.
        const retryTokens = Math.max(config.maxTokens ?? 0, 8192);
        emitLlmLog(
          'warning',
          `AI 配置：大模型返回空内容，使用 ${retryTokens} 输出上限重试一次`,
        );
        setStatus(`空响应，正在重试（输出上限 ${retryTokens}）`);
        text = await request(retryTokens);
      }
      if (controller.signal.aborted) {
        setError('已停止生成，当前页配置没有修改。');
        emitLlmLog('warning', 'AI 配置：已停止');
        return;
      }
      if (text.trim().length === 0) {
        setError(
          '大模型没有返回内容（空响应）。请提高输出上限、降低思维强度，或换用支持流式输出的模型后重试。',
        );
        emitLlmLog('error', 'AI 配置失败：大模型返回空内容');
        return;
      }

      if (mode === 'train') {
        const parsed = parseTrainConfig(text, catalog as AlgorithmCatalog);
        await props.onApply(parsed.config);
        setApplied(parsed);
        message.success(`已用 AI 返回的训练配置覆盖当前页`);
        emitLlmLog(
          'result',
          `AI 配置：已覆盖训练页，${parsed.config.algorithms.length} 个算法`,
        );
      } else if (mode === 'search') {
        const parsed = parseSearchConfig(
          text,
          catalog as AlgorithmCatalog,
          searchCatalog,
        );
        await props.onApply(parsed.config);
        setApplied(parsed);
        message.success(`已用 AI 返回的搜索配置覆盖当前页`);
        emitLlmLog(
          'result',
          `AI 配置：已覆盖搜索页，${parsed.config.algorithms.length} 个算法、trials ${parsed.config.algorithms
            .map((entry) => entry.trials)
            .join('/')}`,
        );
      } else {
        const parsed = parsePreprocessConfig(text, props.stepCatalog as StepCatalog, {
          current: props.currentPreprocess,
          resolve: (value) => snapshot.anonymizer.resolve(value),
          dataFiles: props.dataFiles,
          columnsBySource,
          valuesBySource: resolvedValuesBySource(snapshot),
        });
        await props.onApply(parsed.config);
        setApplied(parsed);
        message.success('已用 AI 返回的预处理配置覆盖当前页');
        emitLlmLog(
          'result',
          `AI 配置：已覆盖预处理页，${parsed.config.steps.length} 个步骤`,
        );
      }
    } catch (failure) {
      if (controller.signal.aborted) {
        setError('已停止生成，当前页配置没有修改。');
        emitLlmLog('warning', 'AI 配置：已停止');
        return;
      }
      const detail =
        failure instanceof LlmError && failure.detail.length > 0
          ? `${failure.message}：${failure.detail}`
          : failure instanceof Error
            ? failure.message
            : describeError(failure);
      setError(detail);
      emitLlmLog('error', `AI 配置失败：${detail}`);
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
      }
      setRunning(false);
      setStatus('');
    }
  };

  const stop = () => {
    controllerRef.current?.abort();
    emitLlmLog('warning', 'AI 配置：正在停止');
  };

  return (
    <Modal
      open={open}
      title={`AI 配置 · ${pageLabel}`}
      onCancel={onClose}
      width={720}
      destroyOnHidden
      footer={[
        <Button key="close" onClick={onClose} disabled={running} data-testid="ai-config-close">
          关闭
        </Button>,
        running ? (
          <Button key="stop" danger onClick={stop} data-testid="ai-config-stop">
            停止
          </Button>
        ) : null,
        <Button
          key="generate"
          type="primary"
          icon={<ThunderboltOutlined />}
          loading={running}
          onClick={() => void generate()}
          data-testid="ai-config-generate"
        >
          {applied === null ? '生成并覆盖' : '重新生成并覆盖'}
        </Button>,
      ]}
    >
      <Alert
        type="warning"
        showIcon
        message={`只会覆盖当前页的${pageLabel}`}
        description={`${otherPageLabel}的设置保持原样。发送前会移除工作区名、路径、文件名和原始单元格；真实列名、标签列名、统计量与模型指标会保留，方便 AI 引用具体列。`}
        style={{ marginBottom: 12 }}
        data-testid="ai-config-scope"
      />

      <Paragraph type="secondary" style={{ fontSize: 12, marginBottom: 8 }}>
        可选说明会一并交给大模型，例如“样本很少，优先稳定模型”或“只保留树模型”。
      </Paragraph>
      <Input.TextArea
        value={instruction}
        onChange={(event) => setInstruction(event.target.value)}
        rows={2}
        placeholder="可选：告诉 AI 你的偏好"
        disabled={running}
        data-testid="ai-config-instruction"
      />

      {!configured ? (
        <Alert
          type="warning"
          showIcon
          message="还没有配置大模型"
          description="配置只保存在当前浏览器。"
          style={{ marginTop: 12 }}
          action={
            <Button
              size="small"
              icon={<SettingOutlined />}
              onClick={openLlmSettings}
              data-testid="ai-config-open-settings"
            >
              去设置
            </Button>
          }
        />
      ) : null}

      {running ? (
        <Space align="center" size={10} style={{ marginTop: 12 }}>
          <Spin size="small" />
          <Text type="secondary">{status.length > 0 ? status : '正在等待大模型…'}</Text>
        </Space>
      ) : null}

      {error !== null ? (
        <Alert
          type="error"
          showIcon
          message="AI 配置没有应用"
          description={error}
          style={{ marginTop: 12 }}
          data-testid="ai-config-error"
        />
      ) : null}

      {applied !== null ? (
        <div data-testid="ai-config-result">
          <Alert
            type="success"
            showIcon
            message="已覆盖当前页配置"
            description={applied.reasoning.length > 0 ? applied.reasoning : '配置已保存到工作区设置。'}
            style={{ marginTop: 12 }}
          />
          {applied.rejected.length > 0 ? (
            <Alert
              type="warning"
              showIcon
              message="以下内容未被采用"
              description={
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {applied.rejected.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              }
              style={{ marginTop: 8 }}
            />
          ) : null}
          {applied.warnings.length > 0 ? (
            <Alert
              type="warning"
              showIcon
              message="注意"
              description={
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {applied.warnings.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              }
              style={{ marginTop: 8 }}
            />
          ) : null}
        </div>
      ) : null}
    </Modal>
  );
}
