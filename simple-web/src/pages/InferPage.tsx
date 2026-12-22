import { useCallback, useEffect, useState } from 'react';
import {
  Alert,
  App,
  Button,
  Checkbox,
  InputNumber,
  Select,
  Space,
  Switch,
  Table,
  Tag,
  Typography,
} from 'antd';
import { DeleteOutlined, PlusOutlined, RocketOutlined, TableOutlined } from '@ant-design/icons';
import { useNavigate } from 'react-router-dom';
import type { InferResult, ModelRow } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import StopTaskButton from '../components/StopTaskButton';

const { Text, Paragraph } = Typography;

interface ModelWeightRow {
  hash: string;
  weight: number;
}

interface RetrainSettings {
  enabled: boolean;
  every_days: number;
  include_train: boolean;
  include_verify: boolean;
}

export default function InferPage() {
  const { workspace, context, reload } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();
  const navigate = useNavigate();

  const [models, setModels] = useState<ModelRow[]>([]);
  const [rows, setRows] = useState<ModelWeightRow[]>([]);
  const [retrain, setRetrain] = useState<RetrainSettings>({
    enabled: false,
    every_days: 30,
    include_train: true,
    include_verify: true,
  });
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<InferResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadModels = useCallback(async () => {
    const page = await client.models.list(workspace, { limit: 200, committed: true });
    setModels(page.models);
    setRows((current) => {
      const available = new Set(page.models.map((model) => model.hash));
      const kept = current.filter((row) => available.has(row.hash));
      if (kept.length > 0) {
        return kept;
      }
      return page.models.map((model) => ({ hash: model.hash, weight: 1 }));
    });
  }, [client, workspace]);

  useEffect(() => {
    void loadModels().catch((failure: unknown) => setError(describeError(failure)));
  }, [loadModels]);

  const addRow = () => {
    const used = new Set(rows.map((row) => row.hash));
    const available = models.find((model) => !used.has(model.hash));
    if (available === undefined) {
      message.info('所有已保存的模型都已加入表格');
      return;
    }
    setRows((current) => [...current, { hash: available.hash, weight: 1 }]);
  };

  const run = async () => {
    setError(null);
    setResult(null);
    if (rows.length === 0) {
      setError('先添加至少一个已保存的模型');
      return;
    }
    if (retrain.enabled && !retrain.include_train && !retrain.include_verify) {
      setError('滚动重训至少要纳入训练集或验证集');
      return;
    }
    setRunning(true);
    try {
      const page = await client.models.list(workspace, { limit: 200, committed: true });
      const saved = new Set(page.models.map((model) => model.hash));
      const stale = rows.find((row) => !saved.has(row.hash));
      if (stale !== undefined) {
        throw new Error(
          `模型 ${stale.hash.slice(0, 10)} 已不再保存；刷新后重新选择`,
        );
      }
      setModels(page.models);
      const payload = await client.commands.infer({
        workspace,
        table: 'test',
        model_hashes: rows.map((row) => row.hash),
        weights: rows.map((row) => row.weight),
        voting_strategy: 'weighted_average',
        retrain_every_days: retrain.enabled ? retrain.every_days : 0,
        retrain_include_train: retrain.include_train,
        retrain_include_verify: retrain.include_verify,
      });
      setResult(payload);
      await reload();
      await loadModels();
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setRunning(false);
    }
  };

  const weightOf = (hash: string): string =>
    result?.weights?.[hash] === undefined ? '' : ` × ${result.weights[hash]}`;

  const updateRetrain = (patch: Partial<RetrainSettings>) =>
    setRetrain((current) => ({ ...current, ...patch }));

  return (
    <>
      <div className="toolbar">
        <Button
          icon={<PlusOutlined />}
          onClick={addRow}
          disabled={models.length === 0 || rows.length >= models.length}
          data-testid="infer-add-model"
        >
          添加模型
        </Button>
        <span className="hint">
          仅列出已保存（已提交）模型；权重为 0 表示该模型不参与加权投票。
        </span>
      </div>

      <Table<ModelWeightRow>
        size="small"
        rowKey="hash"
        pagination={false}
        dataSource={rows}
        locale={{ emptyText: '还没有已保存的模型，先在评估页提交模型' }}
        data-testid="infer-table"
        columns={[
          {
            title: '模型',
            render: (_, row, index) => (
              <Select
                style={{ width: '100%' }}
                value={row.hash}
                data-testid={`infer-model-${index}`}
                options={models.map((model) => ({
                  value: model.hash,
                  label: `${model.algorithm} · ${model.hash.slice(0, 10)}`,
                  disabled: rows.some(
                    (other, otherIndex) =>
                      otherIndex !== index && other.hash === model.hash,
                  ),
                }))}
                onChange={(value: string) =>
                  setRows((current) =>
                    current.map((item, itemIndex) =>
                      itemIndex === index ? { ...item, hash: value } : item,
                    ),
                  )
                }
              />
            ),
          },
          {
            title: '权重',
            width: 180,
            render: (_, row, index) => (
              <InputNumber
                min={0}
                step={0.1}
                value={row.weight}
                style={{ width: 140 }}
                data-testid={`infer-weight-${index}`}
                onChange={(value) =>
                  setRows((current) =>
                    current.map((item, itemIndex) =>
                      itemIndex === index
                        ? { ...item, weight: typeof value === 'number' ? value : 1 }
                        : item,
                    ),
                  )
                }
              />
            ),
          },
          {
            title: '操作',
            width: 80,
            render: (_, row) => (
              <Button
                type="text"
                danger
                aria-label={`移除 ${row.hash.slice(0, 10)}`}
                data-testid="infer-remove-model"
                onClick={() =>
                  setRows((current) => current.filter((item) => item.hash !== row.hash))
                }
              >
                <DeleteOutlined />
              </Button>
            ),
          },
        ]}
      />

      <div
        style={{
          border: '1px solid #e3e6ea',
          borderRadius: 8,
          background: '#fff',
          padding: '24px',
          textAlign: 'center',
          marginTop: 16,
        }}
      >
        <div
          data-testid="infer-retrain-controls"
          style={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 8,
            marginBottom: 16,
          }}
        >
          <Switch
            checked={retrain.enabled}
            data-testid="infer-retrain"
            onChange={(checked) => updateRetrain({ enabled: checked })}
          />
          <span>滚动重训</span>
          <span>每</span>
          <InputNumber
            min={1}
            max={3650}
            value={retrain.every_days}
            disabled={!retrain.enabled}
            style={{ width: 100 }}
            data-testid="infer-retrain-days"
            onChange={(value) =>
              updateRetrain({ every_days: typeof value === 'number' ? value : 1 })
            }
          />
          <span>天 / 行</span>
          <Checkbox
            checked={retrain.include_train}
            disabled={!retrain.enabled}
            data-testid="infer-retrain-include-train"
            onChange={(event) => updateRetrain({ include_train: event.target.checked })}
          >
            训练集
          </Checkbox>
          <Checkbox
            checked={retrain.include_verify}
            disabled={!retrain.enabled}
            data-testid="infer-retrain-include-verify"
            onChange={(event) => updateRetrain({ include_verify: event.target.checked })}
          >
            验证集
          </Checkbox>
        </div>
        <Text type="secondary" style={{ display: 'block', fontSize: 12, marginBottom: 14 }}>
          开启后按 test 日期分块：每 N 天使用所选训练/验证历史，加上该块之前的 test 行和真实标签，
          重训所选模型并沿用其算法与参数，只预测该块；当前块本身不参与训练。
          没有日期列时按 test 行顺序每 N 行一块。
        </Text>
        <Space size={10}>
          <Button
            type="primary"
            size="large"
            icon={<RocketOutlined />}
            loading={running}
            disabled={rows.length === 0}
            onClick={() => void run()}
            data-testid="infer-run"
          >
            开始推理
          </Button>
          <StopTaskButton workspace={workspace} operation="infer" testId="infer-stop" />
        </Space>
        <Paragraph type="secondary" style={{ marginTop: 14, marginBottom: 0, fontSize: 12.5 }}>
          {rows.length} 个已保存模型参与加权投票；输入为交接库的 test 切分。
        </Paragraph>
        {context?.has_handoff === false ? (
          <Text type="warning" style={{ fontSize: 12.5 }}>
            还没有切分，推理会失败。先完成预处理。
          </Text>
        ) : null}
      </div>

      {error !== null ? (
        <Alert
          type="error"
          showIcon
          message="推理失败"
          description={error}
          style={{ marginTop: 16 }}
          data-testid="infer-error"
        />
      ) : null}

      {result !== null ? (
        <div style={{ marginTop: 16 }} data-testid="infer-result">
          <Alert
            type="success"
            showIcon
            message={result.text}
            description={
              <Space direction="vertical" size={4} style={{ marginTop: 6 }}>
                <span>
                  输入：<Text className="mono">{result.input_name}</Text> · {result.row_count} 行
                </span>
                <span>
                  参与模型：
                  {result.model_hashes.map((hash) => (
                    <Tag key={hash} className="mono" style={{ marginLeft: 4 }}>
                      {hash.slice(0, 10)}
                      {weightOf(hash)}
                    </Tag>
                  ))}
                </span>
                {result.retrain !== undefined && result.retrain !== null ? (
                  <span>
                    滚动重训：每 {result.retrain.every_days}{' '}
                    {result.retrain.date_column === '' ? '行' : '天'} ·{' '}
                    {result.retrain.blocks} 个块 ·{' '}
                    {result.retrain.date_column === '' ? (
                      '按行顺序'
                    ) : (
                      <>
                        日期列 <Text className="mono">{result.retrain.date_column}</Text>
                      </>
                    )}
                  </span>
                ) : null}
                <span>
                  结果：<Text className="mono">{result.result_hash.slice(0, 16)}…</Text>
                </span>
              </Space>
            }
            action={
              <Button
                size="small"
                icon={<TableOutlined />}
                onClick={() => navigate(`/workspaces/${encodeURIComponent(workspace)}/results`)}
              >
                看结果
              </Button>
            }
          />
        </div>
      ) : null}
    </>
  );
}
