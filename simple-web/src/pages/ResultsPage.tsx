import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Alert,
  Card,
  Col,
  Descriptions,
  Divider,
  Empty,
  Progress,
  Row,
  Select,
  Space,
  Spin,
  Statistic,
  Table,
  Tag,
  Tooltip,
  Typography,
} from 'antd';
import type { InferenceResultPage, InferenceRow } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import { formatBytes, formatMetric, formatPercent, formatTime } from '../lib/format';

const { Text } = Typography;

const PREDICTION_COLORS = [
  '#1677ff',
  '#52c41a',
  '#faad14',
  '#eb2f96',
  '#722ed1',
  '#13c2c2',
  '#fa541c',
];

const STRATEGY_LABELS: Record<string, string> = {
  single: '单模型',
  majority: '多数投票',
  weighted_average: '加权平均',
};

interface RunModel {
  hash: string;
  weight: number | null;
}

interface ConfusionRow {
  label: string;
  counts: number[];
}

/** One result file, with every model that contributed to it collapsed into a list. */
interface InferenceRun {
  result_hash: string;
  input_hash: string;
  input_name: string;
  row_count: number;
  columns: string[];
  created_at: string;
  job_id: string;
  strategy: string;
  models: RunModel[];
  files: InferenceRow['files'];
}

function groupRuns(rows: InferenceRow[]): InferenceRun[] {
  const groups = new Map<string, InferenceRun>();
  for (const row of rows) {
    const weight = row.weights?.weights?.[row.model_hash];
    const model = {
      hash: row.model_hash,
      weight: typeof weight === 'number' ? weight : null,
    };
    const existing = groups.get(row.result_hash);
    if (existing === undefined) {
      groups.set(row.result_hash, {
        result_hash: row.result_hash,
        input_hash: row.input_hash,
        input_name: row.input_name,
        row_count: row.row_count,
        columns: row.columns,
        created_at: row.created_at,
        job_id: row.job_id,
        strategy: row.weights?.strategy ?? 'single',
        models: [model],
        files: row.files,
      });
      continue;
    }
    // The inference table is keyed by (result, model); a repeated record can
    // only be a different job that reproduced the same result.
    if (!existing.models.some((item) => item.hash === model.hash)) {
      existing.models.push(model);
    }
  }
  return [...groups.values()];
}

function strategyLabel(value: string): string {
  return STRATEGY_LABELS[value] ?? value;
}

function predictionLabel(value: string): string {
  return value.length === 0 ? '（空）' : value;
}

export default function ResultsPage() {
  const { workspace, revision } = useWorkspace();
  const client = useClient();
  const [inferences, setInferences] = useState<InferenceRow[]>([]);
  const [recordCount, setRecordCount] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [chosenHash, setChosenHash] = useState('');
  const [page, setPage] = useState<InferenceResultPage | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [detailLoading, setDetailLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      // The selector is grouped by result file; 500 model rows cover far more
      // results than the page can display while keeping every model visible.
      const loaded = await client.inferences.list(workspace, { limit: 500 });
      setInferences(loaded.inferences);
      setRecordCount(loaded.count);
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setLoading(false);
    }
  }, [client, workspace]);

  useEffect(() => {
    void load();
  }, [load, revision]);

  const runs = useMemo(() => groupRuns(inferences), [inferences]);
  const selectedRun = runs.find((run) => run.result_hash === chosenHash) ?? runs[0] ?? null;
  const activeHash = selectedRun?.result_hash ?? '';

  useEffect(() => {
    if (activeHash.length === 0) {
      setPage(null);
      setDetailLoading(false);
      return;
    }
    let cancelled = false;
    setError(null);
    setDetailLoading(true);
    void (async () => {
      try {
        const loaded = await client.inferences.rows(workspace, activeHash, {
          offset: Math.max(0, (pageNumber - 1) * pageSize),
          limit: pageSize,
        });
        if (!cancelled) {
          setPage(loaded);
        }
      } catch (failure) {
        if (!cancelled) {
          setError(describeError(failure));
        }
      } finally {
        if (!cancelled) {
          setDetailLoading(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeHash, client, pageNumber, pageSize, workspace]);

  const pageForRun =
    page !== null && page.result_hash === activeHash ? page : null;
  const summary = pageForRun?.summary ?? null;
  const metrics = summary?.metrics ?? null;
  const predictionColumn = summary?.prediction_column ?? 'model_prediction';
  const totalPredictions =
    summary?.predictions.reduce((sum, item) => sum + item.count, 0) ?? 0;
  const predictionColor = (label: string): string => {
    const index = summary?.predictions.findIndex((item) => item.label === label) ?? -1;
    return index >= 0
      ? PREDICTION_COLORS[index % PREDICTION_COLORS.length]
      : '#8c8c8c';
  };
  const fileStatus = (file: InferenceRow['files']['result']): string =>
    file.exists
      ? `${file.name} · ${formatBytes(file.bytes)}`
      : `${file.name} · 已缺失`;

  return (
    <>
      {error !== null ? (
        <Alert
          type="error"
          showIcon
          message="读取结果失败"
          description={error}
          style={{ marginBottom: 12 }}
        />
      ) : null}

      <Card size="small" title="推理结果" loading={loading} data-testid="results-card">
        {runs.length === 0 ? (
          <Empty description="还没有推理结果" image={Empty.PRESENTED_IMAGE_SIMPLE} />
        ) : (
          <>
            <Select
              showSearch
              data-testid="results-select"
              value={activeHash}
              style={{ width: '100%' }}
              optionFilterProp="label"
              placeholder="选择一次推理结果"
              options={runs.map((run) => ({
                value: run.result_hash,
                label: `${run.input_name} · ${run.result_hash.slice(0, 12)}… · ${run.row_count} 行 · ${run.models.length} 个模型 · ${formatTime(run.created_at)}`,
              }))}
              onChange={(value: string) => {
                setChosenHash(value);
                setPageNumber(1);
              }}
            />
            <Text type="secondary" style={{ fontSize: 12 }}>
              共 {runs.length} 次推理结果。选择一次查看预测分布、模型权重、运行信息和完整输出。
              {recordCount > inferences.length
                ? ` 当前加载最近 ${inferences.length} 条模型记录（共 ${recordCount} 条）。`
                : ''}
            </Text>
          </>
        )}
      </Card>

      {selectedRun === null ? null : (
        <Card
          size="small"
          title={`本次推理 · ${selectedRun.input_name}`}
          style={{ marginTop: 12 }}
          data-testid="results-detail"
        >
          <Spin spinning={detailLoading}>
            <Space size={32} wrap>
              <Statistic title="推理行数" value={selectedRun.row_count} />
              <Statistic
                title="特征列"
                value={summary?.feature_columns ?? Math.max(selectedRun.columns.length - 1, 0)}
              />
              <Statistic title="预测类别" value={summary?.label_count ?? '—'} />
              <Statistic title="参与模型" value={selectedRun.models.length} />
            </Space>

            <Divider orientation="left" orientationMargin={0}>
              预测质量（对照真实标签）
            </Divider>
            {summary === null ? (
              <div style={{ minHeight: 100 }} />
            ) : metrics === null ? (
              <Text type="secondary">
                {summary.label_column === ''
                  ? '本次输入的列里没有真实标签，无法计算正确率、平衡正确率等指标。'
                  : `标签列「${summary.label_column}」没有可用于对照的值。`}
              </Text>
            ) : (
              <div data-testid="results-metrics">
                <Text type="secondary" style={{ display: 'block', fontSize: 12 }}>
                  真实标签列：{summary.label_column} · 参与对照 {metrics.rows} 行
                </Text>
                <Space size={28} wrap style={{ marginTop: 6 }}>
                  <Statistic
                    title="正确率 accuracy"
                    value={formatMetric(metrics.accuracy)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="平衡正确率 balanced_accuracy"
                    value={formatMetric(metrics.balanced_accuracy)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="宏精确率 precision_macro"
                    value={formatMetric(metrics.precision_macro)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="宏召回率 recall_macro"
                    value={formatMetric(metrics.recall_macro)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="F1 宏平均 f1_macro"
                    value={formatMetric(metrics.f1_macro)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="F1 加权 f1_weighted"
                    value={formatMetric(metrics.f1_weighted)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="MCC"
                    value={formatMetric(metrics.mcc)}
                    valueStyle={{ fontSize: 18 }}
                  />
                  <Statistic
                    title="Kappa"
                    value={formatMetric(metrics.kappa)}
                    valueStyle={{ fontSize: 18 }}
                  />
                </Space>
                <Text strong style={{ display: 'block', marginTop: 12, marginBottom: 6 }}>
                  混淆矩阵（行 = 真实，列 = 预测）
                </Text>
                <Table<ConfusionRow>
                  size="small"
                  rowKey="label"
                  pagination={false}
                  dataSource={metrics.labels.map((label, rowIndex) => ({
                    label,
                    counts: metrics?.confusion_matrix[rowIndex] ?? [],
                  }))}
                  columns={[
                    {
                      title: '真实 \\ 预测',
                      dataIndex: 'label',
                      width: 140,
                      render: (value: string) => <Tag>{predictionLabel(value)}</Tag>,
                    },
                    ...metrics.labels.map((label, columnIndex) => ({
                      title: predictionLabel(label),
                      width: 90,
                      render: (_value: unknown, row: ConfusionRow) =>
                        row.counts[columnIndex] ?? 0,
                    })),
                    {
                      title: '合计',
                      width: 80,
                      render: (_value: unknown, row: ConfusionRow) =>
                        row.counts.reduce((total, value) => total + value, 0),
                    },
                  ]}
                />
              </div>
            )}

            <Divider orientation="left" orientationMargin={0}>
              预测分布
            </Divider>
            <Row gutter={24}>
              <Col xs={24} md={14}>
                {summary === null ? (
                  <div style={{ minHeight: 120 }} />
                ) : summary.predictions.length === 0 ? (
                  <Text type="secondary">结果文件里还没有预测值。</Text>
                ) : (
                  <div data-testid="results-distribution">
                    {summary.predictions.map((item) => {
                      const ratio =
                        totalPredictions === 0 ? 0 : item.count / totalPredictions;
                      return (
                        <div key={item.label} style={{ marginBottom: 8 }}>
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              marginBottom: 2,
                            }}
                          >
                            <Tag color={predictionColor(item.label)}>
                              {predictionLabel(item.label)}
                            </Tag>
                            <Text type="secondary" style={{ fontSize: 12 }}>
                              {item.count} 行 · {formatPercent(ratio)}
                            </Text>
                          </div>
                          <Progress
                            percent={ratio * 100}
                            showInfo={false}
                            strokeColor={predictionColor(item.label)}
                            size="small"
                          />
                        </div>
                      );
                    })}
                  </div>
                )}
              </Col>
              <Col xs={24} md={10}>
                <Table<RunModel>
                  size="small"
                  rowKey="hash"
                  pagination={false}
                  dataSource={selectedRun.models}
                  columns={[
                    {
                      title: '参与模型',
                      dataIndex: 'hash',
                      render: (value: string) => (
                        <Tooltip title={value}>
                          <span className="mono">{value.slice(0, 12)}…</span>
                        </Tooltip>
                      ),
                    },
                    {
                      title: '权重',
                      dataIndex: 'weight',
                      width: 80,
                      render: (value: number | null) => (value === null ? '—' : value),
                    },
                  ]}
                />
              </Col>
            </Row>

            <Divider orientation="left" orientationMargin={0}>
              运行信息
            </Divider>
            <Descriptions size="small" column={2} bordered>
              <Descriptions.Item label="输入名称">
                {selectedRun.input_name}
              </Descriptions.Item>
              <Descriptions.Item label="推理时间">
                {formatTime(selectedRun.created_at)}
              </Descriptions.Item>
              <Descriptions.Item label="结果哈希">
                <span className="mono-cell" style={{ wordBreak: 'break-all' }}>
                  {selectedRun.result_hash}
                </span>
              </Descriptions.Item>
              <Descriptions.Item label="输入哈希">
                <span className="mono-cell" style={{ wordBreak: 'break-all' }}>
                  {selectedRun.input_hash}
                </span>
              </Descriptions.Item>
              <Descriptions.Item label="任务">
                {selectedRun.job_id.length > 0 ? selectedRun.job_id : '—'}
              </Descriptions.Item>
              <Descriptions.Item label="投票策略">
                {strategyLabel(selectedRun.strategy)}
              </Descriptions.Item>
              <Descriptions.Item label="结果文件">
                {fileStatus(selectedRun.files.result)}
              </Descriptions.Item>
              <Descriptions.Item label="输入文件">
                {fileStatus(selectedRun.files.input)}
              </Descriptions.Item>
            </Descriptions>

            <Divider orientation="left" orientationMargin={0}>
              结果列（{selectedRun.columns.length}）
            </Divider>
            <div
              data-testid="results-columns"
              style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}
            >
              {selectedRun.columns.map((column) => (
                <Tag
                  key={column}
                  color={column === predictionColumn ? 'green' : undefined}
                  className="mono"
                >
                  {column}
                  {column === predictionColumn ? ' · 预测' : ''}
                </Tag>
              ))}
            </div>

            <Divider orientation="left" orientationMargin={0}>
              结果预览
            </Divider>
            {pageForRun === null ? (
              <div style={{ minHeight: 180 }} />
            ) : (
              <Table
                size="small"
                rowKey={(_, index) => String(pageForRun.offset + (index ?? 0))}
                dataSource={pageForRun.rows}
                data-testid="results-preview"
                scroll={{ x: true }}
                pagination={{
                  current: pageNumber,
                  pageSize,
                  total: pageForRun.total,
                  showSizeChanger: true,
                  pageSizeOptions: ['10', '20', '50', '100'],
                  size: 'small',
                  onChange: (nextPage, nextSize) => {
                    setPageNumber(nextPage);
                    setPageSize(nextSize);
                  },
                }}
                columns={pageForRun.columns.map((column) => ({
                  title: column,
                  dataIndex: column,
                  render: (value: unknown) =>
                    column === predictionColumn ? (
                      <Tag color={predictionColor(String(value ?? ''))}>
                        {predictionLabel(String(value ?? ''))}
                      </Tag>
                    ) : (
                      <span className="mono-cell">{String(value ?? '')}</span>
                    ),
                }))}
              />
            )}
          </Spin>
        </Card>
      )}
    </>
  );
}
