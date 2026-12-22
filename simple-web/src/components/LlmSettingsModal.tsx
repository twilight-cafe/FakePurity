import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, App, Button, Input, InputNumber, Modal, Select, Space, Typography } from 'antd';
import { ApiOutlined, ReloadOutlined } from '@ant-design/icons';
import { LlmError, listModels, type LlmModel, type LlmReasoningEffort } from 'fakedream-sdk';
import {
  DEFAULT_LLM_SETTINGS,
  REASONING_EFFORTS,
  loadLlmSettings,
  saveLlmSettings,
  type LlmSettings,
} from '../llm/config';

const { Text, Paragraph } = Typography;

interface Props {
  open: boolean;
  onClose(): void;
}

interface PlatformPreset {
  key: string;
  label: string;
  baseUrl: string;
}

/** Common OpenAI-compatible endpoints.  Custom keeps the URL editable. */
const PLATFORMS: PlatformPreset[] = [
  { key: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1' },
  { key: 'deepseek', label: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1' },
  { key: 'moonshot', label: 'Moonshot / Kimi', baseUrl: 'https://api.moonshot.cn/v1' },
  { key: 'zhipu', label: '智谱 BigModel', baseUrl: 'https://open.bigmodel.cn/api/paas/v4' },
  { key: 'siliconflow', label: 'SiliconFlow', baseUrl: 'https://api.siliconflow.cn/v1' },
  {
    key: 'dashscope',
    label: '阿里云百炼',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  },
  { key: 'openrouter', label: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1' },
  { key: 'groq', label: 'Groq', baseUrl: 'https://api.groq.com/openai/v1' },
  { key: 'together', label: 'Together', baseUrl: 'https://api.together.xyz/v1' },
  { key: 'ollama', label: 'Ollama（本地）', baseUrl: 'http://127.0.0.1:11434/v1' },
  { key: 'lmstudio', label: 'LM Studio（本地）', baseUrl: 'http://localhost:1234/v1' },
  { key: 'custom', label: '自定义', baseUrl: '' },
];

const PLATFORM_BY_KEY = new Map(PLATFORMS.map((item) => [item.key, item]));
const PLATFORM_BY_URL = new Map(
  PLATFORMS.filter((item) => item.baseUrl.length > 0).map((item) => [item.baseUrl, item.key]),
);

const REASONING_LABELS: Record<LlmReasoningEffort, string> = {
  auto: '自动（不发送）',
  none: '关闭（none）',
  minimal: '最低（minimal）',
  low: '低（low）',
  medium: '中（medium）',
  high: '高（high）',
  xhigh: '极高（xhigh）',
};

type ModelMode = 'idle' | 'querying' | 'list' | 'manual';

function queryDetail(failure: unknown): string {
  if (failure instanceof LlmError && failure.detail.length > 0) {
    return `${failure.message}：${failure.detail}`;
  }
  return failure instanceof Error ? failure.message : String(failure);
}

/**
 * The console-wide settings dialog.  The LLM document lives in this browser,
 * never in the Python workspace settings.  A provider's `/models` endpoint is
 * queried so the model name is a dropdown; manual input only appears after that
 * query fails or is unavailable.
 */
export default function LlmSettingsModal({ open, onClose }: Props) {
  const { message } = App.useApp();
  const [settings, setSettings] = useState<LlmSettings>(() => loadLlmSettings());
  const [platform, setPlatform] = useState('custom');
  const [modelMode, setModelMode] = useState<ModelMode>('idle');
  const [models, setModels] = useState<LlmModel[]>([]);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (open) {
      const stored = loadLlmSettings();
      setSettings(stored);
      setPlatform(PLATFORM_BY_URL.get(stored.baseUrl.trim()) ?? 'custom');
      setModelMode('idle');
      setModels([]);
      setQueryError(null);
      setError(null);
    } else {
      controllerRef.current?.abort();
    }
  }, [open]);

  useEffect(
    () => () => {
      controllerRef.current?.abort();
    },
    [],
  );

  const queryModels = useCallback(async () => {
    const baseUrl = settings.baseUrl.trim();
    if (baseUrl.length === 0) {
      setModelMode('idle');
      return;
    }
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    setModelMode('querying');
    setQueryError(null);
    try {
      const list = await listModels(
        { baseUrl, apiKey: settings.apiKey.trim() || undefined },
        { signal: controller.signal },
      );
      if (controller.signal.aborted) {
        return;
      }
      setModels(list);
      setModelMode('list');
    } catch (failure) {
      if (controller.signal.aborted) {
        return;
      }
      setModels([]);
      setModelMode('manual');
      setQueryError(queryDetail(failure));
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
      }
    }
  }, [settings.baseUrl, settings.apiKey]);

  useEffect(() => {
    if (!open) {
      return;
    }
    if (settings.baseUrl.trim().length === 0) {
      setModelMode('idle');
      setModels([]);
      setQueryError(null);
      return;
    }
    const timer = window.setTimeout(() => void queryModels(), 600);
    return () => {
      window.clearTimeout(timer);
      controllerRef.current?.abort();
    };
  }, [open, queryModels]);

  const patch = (next: Partial<LlmSettings>) => {
    setError(null);
    setSettings((current) => ({ ...current, ...next }));
  };

  const choosePlatform = (key: string) => {
    setPlatform(key);
    const preset = PLATFORM_BY_KEY.get(key);
    if (preset !== undefined && preset.baseUrl.length > 0) {
      patch({ baseUrl: preset.baseUrl });
    }
  };

  const save = () => {
    const baseUrl = settings.baseUrl.trim();
    const model = settings.model.trim();
    if (baseUrl.length === 0 || model.length === 0) {
      setError('接口地址和模型名不能为空');
      return;
    }
    try {
      saveLlmSettings({
        ...settings,
        baseUrl,
        model,
        maxTokens:
          settings.maxTokens === null || settings.maxTokens <= 0
            ? null
            : Math.trunc(settings.maxTokens),
      });
      message.success('大模型设置已保存到当前浏览器');
      onClose();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    }
  };

  const valid = settings.baseUrl.trim().length > 0 && settings.model.trim().length > 0;
  const custom = platform === 'custom';
  const modelOptions = [...new Set([
    ...(settings.model.length > 0 ? [settings.model] : []),
    ...models.map((model) => model.id),
  ])].map((id) => ({ value: id, label: id }));

  return (
    <Modal
      open={open}
      title="设置"
      onCancel={onClose}
      onOk={save}
      okText="保存"
      cancelText="取消"
      okButtonProps={{ disabled: !valid, 'data-testid': 'llm-settings-save' }}
      cancelButtonProps={{ 'data-testid': 'llm-settings-cancel' }}
      destroyOnHidden
      width={640}
    >
      <div className="settings-block">
        <div className="settings-block-title">大模型</div>
        <div className="settings-note" style={{ marginTop: 0, marginBottom: 12 }}>
          配置只保存在当前浏览器的 localStorage，不会写入后端或上传到 FakeDream
          服务。解释页面和“AI 配置”会把该工作区脱敏后的汇总信息发送到下面配置的接口。
        </div>

        <div className="form-row">
          <label htmlFor="llm-platform">平台</label>
          <div>
            <Select
              id="llm-platform"
              style={{ width: '100%' }}
              value={platform}
              onChange={choosePlatform}
              options={PLATFORMS.map((item) => ({ value: item.key, label: item.label }))}
              data-testid="llm-platform"
            />
            <div className="hint" style={{ marginTop: 3 }}>
              内置常见 OpenAI 兼容平台；需要其他地址时选择“自定义”。
            </div>
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-base-url">接口地址</label>
          <div>
            <Input
              id="llm-base-url"
              value={settings.baseUrl}
              onChange={(event) => patch({ baseUrl: event.target.value })}
              placeholder={DEFAULT_LLM_SETTINGS.baseUrl}
              prefix={<ApiOutlined />}
              disabled={!custom}
              data-testid="llm-base-url"
            />
            <div className="hint" style={{ marginTop: 3 }}>
              OpenAI 兼容的 API 根地址；也可以直接填写完整的 /chat/completions 地址。
            </div>
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-api-key">API Key</label>
          <div>
            <Input.Password
              id="llm-api-key"
              value={settings.apiKey}
              onChange={(event) => patch({ apiKey: event.target.value })}
              placeholder="留空表示该服务不需要鉴权"
              data-testid="llm-api-key"
            />
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-model">模型</label>
          <div>
            {modelMode === 'list' ? (
              <Select
                id="llm-model"
                style={{ width: '100%' }}
                showSearch
                value={settings.model.length > 0 ? settings.model : undefined}
                placeholder={`已发现 ${models.length} 个模型，请选择`}
                options={modelOptions}
                optionFilterProp="label"
                onChange={(value) => patch({ model: String(value) })}
                data-testid="llm-model"
              />
            ) : modelMode === 'manual' ? (
              <Input
                id="llm-model"
                value={settings.model}
                onChange={(event) => patch({ model: event.target.value })}
                placeholder="模型列表不可用，手动填写模型名"
                data-testid="llm-model"
              />
            ) : (
              <Select
                id="llm-model"
                style={{ width: '100%' }}
                disabled
                loading={modelMode === 'querying'}
                placeholder={
                  modelMode === 'querying' ? '正在查询模型列表…' : '填写接口地址后自动查询模型'
                }
                data-testid="llm-model"
              />
            )}
            <Space size={8} style={{ marginTop: 4 }}>
              <Button
                size="small"
                icon={<ReloadOutlined />}
                loading={modelMode === 'querying'}
                disabled={settings.baseUrl.trim().length === 0}
                onClick={() => void queryModels()}
                data-testid="llm-models-refresh"
              >
                {modelMode === 'manual' ? '重新查询模型' : '查询模型'}
              </Button>
              {modelMode === 'list' ? (
                <Text type="secondary" style={{ fontSize: 12 }}>
                  已获取 {models.length} 个模型
                </Text>
              ) : null}
            </Space>
            {queryError !== null ? (
              <Alert
                type="warning"
                showIcon
                message="模型列表查询失败，已允许手动填写"
                description={queryError}
                style={{ marginTop: 8 }}
                data-testid="llm-models-error"
              />
            ) : null}
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-reasoning-effort">思维强度</label>
          <div>
            <Select
              id="llm-reasoning-effort"
              style={{ width: 220 }}
              value={settings.reasoningEffort}
              onChange={(value: LlmReasoningEffort) => patch({ reasoningEffort: value })}
              options={REASONING_EFFORTS.map((value) => ({
                value,
                label: REASONING_LABELS[value],
              }))}
              data-testid="llm-reasoning-effort"
            />
            <div className="hint" style={{ marginTop: 3 }}>
              以 reasoning_effort 发送给 OpenAI 兼容模型；自动不发送该字段，其他模型通常会忽略未知字段。
            </div>
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-temperature">温度</label>
          <div>
            <InputNumber
              id="llm-temperature"
              min={0}
              max={2}
              step={0.1}
              value={settings.temperature}
              onChange={(value) => patch({ temperature: value ?? 0.2 })}
              style={{ width: 140 }}
              data-testid="llm-temperature"
            />
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="llm-max-tokens">最大输出 tokens</label>
          <div>
            <InputNumber
              id="llm-max-tokens"
              min={0}
              step={256}
              value={settings.maxTokens}
              onChange={(value) => patch({ maxTokens: value === null ? null : Number(value) })}
              style={{ width: 160 }}
              data-testid="llm-max-tokens"
            />
            <div className="hint" style={{ marginTop: 3 }}>
              留空或 0 表示不显式限制。思考模型的思维 token 也计入输出上限，建议至少 4096。
            </div>
          </div>
        </div>

        {error !== null ? <Text type="danger">{error}</Text> : null}
      </div>

      <Paragraph type="secondary" style={{ fontSize: 12, marginTop: 12, marginBottom: 0 }}>
        浏览器直连该接口，请确保服务允许当前页面的 CORS 请求。
      </Paragraph>
    </Modal>
  );
}
