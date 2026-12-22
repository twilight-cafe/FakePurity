import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Alert,
  Button,
  Card,
  Collapse,
  Space,
  Spin,
  Tag,
  Typography,
} from 'antd';
import { BulbOutlined, ReloadOutlined } from '@ant-design/icons';
import {
  LlmError,
  chatCompletion,
  type InferenceRow,
  type ModelRow,
  type SearchTrial,
  type SplitName,
} from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import {
  EXPLAIN_BLOCKS,
  buildAnalysisMessages,
  parseAnalysis,
  type AnalysisResult,
  type AnalysisSeverity,
  type ProjectData,
  type SplitSummary,
} from '../llm/analysis';
import {
  LLM_SETTINGS_EVENT,
  isLlmConfigured,
  loadLlmSettings,
  type LlmSettings,
} from '../llm/config';
import { emitLlmLog } from '../llm/log';
import ExplainBlocks from './explain/ExplainBlocks';

const { Text, Paragraph } = Typography;

const SPLITS: SplitName[] = ['train', 'verify', 'test'];

const SEVERITY: Record<AnalysisSeverity, { color: string; label: string }> = {
  info: { color: 'blue', label: '正常' },
  warning: { color: 'orange', label: '需关注' },
  critical: { color: 'red', label: '风险' },
};

export default function ExplainPage() {
  const { workspace, context, openLlmSettings } = useWorkspace();
  const client = useClient();

  const [data, setData] = useState<ProjectData | null>(null);
  const [llmSettings, setLlmSettings] = useState<LlmSettings>(() => loadLlmSettings());

  const [running, setRunning] = useState(false);
  const [stream, setStream] = useState('');
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stopped, setStopped] = useState(false);
  const streamRef = useRef('');
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      controllerRef.current?.abort();
    },
    [],
  );

  useEffect(() => {
    const sync = () => setLlmSettings(loadLlmSettings());
    window.addEventListener(LLM_SETTINGS_EVENT, sync);
    window.addEventListener('storage', sync);
    return () => {
      window.removeEventListener(LLM_SETTINGS_EVENT, sync);
      window.removeEventListener('storage', sync);
    };
  }, []);

  const loadProject = useCallback(async (): Promise<ProjectData> => {
    const [modelsPage, inferencePage, trialPage] = await Promise.all([
      client.models.list(workspace, { limit: 200 }),
      client.inferences.list(workspace, { limit: 100 }),
      client.search.trials(workspace, { limit: 500 }),
    ]);
    const splits = await Promise.all(
      SPLITS.map(async (split): Promise<SplitSummary> => {
        try {
          const page = await client.data.handoff(workspace, { table: split, limit: 1 });
          return {
            split,
            rows: page.total,
            columns: page.columns.map((column) => column.name),
            ok: page.has_handoff,
          };
        } catch {
          return { split, rows: 0, columns: [], ok: false };
        }
      }),
    );
    return {
      workspace: {
        name: workspace,
        description: context?.description ?? '',
        stage: context?.stage.name ?? '',
        updated_at: context?.updated_at ?? '',
        counts: {
          datasets: context?.counts.data ?? 0,
          models: context?.counts.models ?? 0,
          evaluations: context?.counts.evaluations ?? 0,
          inferences: context?.counts['infer/result'] ?? 0,
        },
        has_handoff: context?.has_handoff ?? false,
      },
      splits,
      models: modelsPage.models as ModelRow[],
      trials: trialPage.trials as SearchTrial[],
      inferences: inferencePage.inferences as InferenceRow[],
    };
  }, [client, workspace, context]);

  const start = async () => {
    if (running) {
      return;
    }
    const current = loadLlmSettings();
    setLlmSettings(current);
    setStopped(false);
    if (!isLlmConfigured(current)) {
      emitLlmLog('warning', '还没有配置大模型接口，先打开右上角设置');
      setError('先点击右上角的“设置”，填写大模型接口地址和模型名。');
      openLlmSettings();
      return;
    }
    setRunning(true);
    setAnalysis(null);
    setStream('');
    setError(null);
    setStopped(false);
    streamRef.current = '';
    emitLlmLog('info', '开始收集工作区概况');
    const controller = new AbortController();
    controllerRef.current = controller;
    try {
      const snapshot = await loadProject();
      if (controller.signal.aborted) {
        setStopped(true);
        emitLlmLog('warning', '分析已停止');
        return;
      }
      setData(snapshot);
      emitLlmLog(
        'info',
        `项目数据就绪：${snapshot.models.length} 个模型、${snapshot.trials.length} 次搜索试验、${snapshot.inferences.length} 条推理记录`,
      );
      const messages = buildAnalysisMessages(snapshot);
      emitLlmLog('info', `调用大模型 ${current.model}`);
      const text = await chatCompletion(
        {
          baseUrl: current.baseUrl,
          model: current.model,
          apiKey: current.apiKey || undefined,
          temperature: current.temperature,
          maxTokens: current.maxTokens ?? undefined,
          reasoningEffort: current.reasoningEffort,
        },
        messages,
        {
          signal: controller.signal,
          callbacks: {
            onStatus: (message) => emitLlmLog('info', message),
            onText: (delta) => {
              streamRef.current += delta;
              setStream(streamRef.current);
              emitLlmLog('progress', delta);
            },
          },
        },
      );
      if (controller.signal.aborted) {
        setStopped(true);
        emitLlmLog('warning', '分析已停止');
        return;
      }
      if (text.trim().length === 0) {
        throw new Error('大模型没有返回内容');
      }
      emitLlmLog('info', `接收完成，共 ${text.length} 字符`);
      const result = parseAnalysis(text);
      setAnalysis(result);
      emitLlmLog(
        'result',
        `分析完成：${result.sections.length} 个板块、${result.recommendations.length} 条建议`,
      );
    } catch (failure) {
      if (controller.signal.aborted) {
        setStopped(true);
        emitLlmLog('warning', '分析已停止');
      } else {
        const detail =
          failure instanceof LlmError && failure.detail.length > 0
            ? `${failure.message}：${failure.detail}`
            : describeError(failure);
        setError(detail);
        emitLlmLog('error', detail);
      }
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
      }
      setRunning(false);
    }
  };

  const stopAnalysis = () => {
    controllerRef.current?.abort();
    emitLlmLog('warning', '正在停止大模型分析');
  };

  const configured = isLlmConfigured(llmSettings);
  const critical = analysis?.sections.some((section) => section.severity === 'critical') ?? false;
  const referenced = new Set(analysis?.sections.flatMap((section) => section.data) ?? []);

  return (
    <Card
      size="small"
      title="大模型分析"
            extra={
              analysis === null ? null : (
                <Button
                  size="small"
                  icon={<ReloadOutlined />}
                  loading={running}
                  onClick={() => void start()}
                  data-testid="explain-restart"
                >
                  重新分析
                </Button>
              )
            }
          >
            {analysis === null && !running ? (
              <div className="explain-cta" data-testid="explain-start-panel">
                <BulbOutlined className="explain-cta-icon" />
                <Paragraph type="secondary" style={{ margin: '10px auto 16px', maxWidth: 420 }}>
                  将工作区的数据概况、模型指标、搜索记录和推理结果汇总后交给大模型，
                  由它决定分析板块，并把每个板块的结论与对应数据放在一起展示。
                </Paragraph>
                <Button
                  type="primary"
                  size="large"
                  icon={<BulbOutlined />}
                  onClick={() => void start()}
                  data-testid="explain-start"
                >
                  开始解释
                </Button>
                {configured ? (
                  <div className="hint" style={{ marginTop: 12 }}>
                    使用 {llmSettings.model} @ {llmSettings.baseUrl}
                  </div>
                ) : (
                  <Alert
                    type="warning"
                    showIcon
                    style={{ marginTop: 16, textAlign: 'left' }}
                    message="还没有配置大模型"
                    description="配置只保存在当前浏览器。"
                    action={
                      <Button size="small" onClick={openLlmSettings} data-testid="explain-open-settings">
                        去设置
                      </Button>
                    }
                  />
                )}
              </div>
            ) : null}

            {running ? (
              <div data-testid="explain-loading">
                <Space align="center" size={10} style={{ marginBottom: 12 }}>
                  <Spin size="small" />
                  <Text>正在调用大模型，实时状态可在下方控制台查看…</Text>
                  <Button danger size="small" onClick={stopAnalysis} data-testid="explain-stop">
                    停止分析
                  </Button>
                </Space>
                {stream.length > 0 ? (
                  <pre className="explain-stream" data-testid="explain-stream">
                    {stream}
                  </pre>
                ) : null}
              </div>
            ) : null}

            {stopped && !running ? (
              <Alert
                type="warning"
                showIcon
                message="分析已停止"
                description="已中断大模型请求，可以重新开始。"
                style={{ marginTop: 12 }}
                data-testid="explain-stopped"
              />
            ) : null}

            {analysis !== null ? (
              <div data-testid="explain-result">
                <Alert
                  type={critical ? 'warning' : 'info'}
                  showIcon
                  message="总体结论"
                  description={<span className="explain-analysis-text">{analysis.summary}</span>}
                  style={{ marginBottom: 12 }}
                />
                {analysis.sections.map((section, index) => (
                  <Card
                    key={`${section.title}-${index}`}
                    size="small"
                    className="section"
                    data-testid={`explain-section-${index}`}
                    title={
                      <Space size={8} wrap>
                        <Text strong>{section.title}</Text>
                        <Tag color={SEVERITY[section.severity].color}>
                          {SEVERITY[section.severity].label}
                        </Tag>
                      </Space>
                    }
                  >
                    <Paragraph className="explain-analysis-text" style={{ marginBottom: 10 }}>
                      {section.analysis}
                    </Paragraph>
                    {section.data.length > 0 ? (
                      <ExplainBlocks data={data} blocks={section.data} />
                    ) : null}
                  </Card>
                ))}
                {analysis.recommendations.length > 0 ? (
                  <Card size="small" className="section" title="建议">
                    <ul className="explain-recommendations">
                      {analysis.recommendations.map((item, index) => (
                        <li key={`${item}-${index}`}>{item}</li>
                      ))}
                    </ul>
                  </Card>
                ) : null}
                {referenced.size === 0 ? (
                  <Card size="small" className="section" title="项目数据">
                    <ExplainBlocks data={data} blocks={EXPLAIN_BLOCKS} />
                  </Card>
                ) : null}
                <Collapse
                  ghost
                  items={[
                    {
                      key: 'raw',
                      label: '大模型原始输出',
                      children: <pre className="explain-stream">{analysis.raw}</pre>,
                    },
                  ]}
                />
              </div>
            ) : null}

            {error !== null ? (
              <Alert
                type="error"
                showIcon
                message="大模型分析失败"
                description={error}
                style={{ marginTop: 12 }}
                data-testid="explain-error"
              />
            ) : null}
    </Card>
  );
}
