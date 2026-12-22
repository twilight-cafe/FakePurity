import { Card, Empty, Space, Statistic, Table, Tag, Typography } from 'antd';
import type { SearchTrial } from 'fakedream-sdk';
import { formatMetric, formatTime, summarizeParams } from '../../lib/format';
import { stageLabel } from '../../lib/stage';
import {
  EXPLAIN_BLOCK_LABELS,
  type ExplainBlock,
  type ProjectData,
} from '../../llm/analysis';

const { Text } = Typography;

interface Props {
  data: ProjectData | null;
  blocks: readonly ExplainBlock[];
}

/** One renderer per data block, reused by the data column and each LLM section. */
export default function ExplainBlocks({ data, blocks }: Props) {
  if (data === null) {
    return null;
  }

  const rankedModels = [...data.models].sort(
    (left, right) =>
      (right.metrics?.verify?.balanced_accuracy ?? -1) -
      (left.metrics?.verify?.balanced_accuracy ?? -1),
  );
  const scoredTrials = data.trials
    .filter((trial) => trial.score !== null)
    .sort((left, right) => (right.score ?? -1) - (left.score ?? -1));
  const bestTrial = scoredTrials[0];

  return (
    <Space direction="vertical" size={10} style={{ width: '100%' }}>
      {blocks.map((block) => (
        <div key={block} data-testid={`explain-block-${block}`}>
          <Card
            size="small"
            title={EXPLAIN_BLOCK_LABELS[block]}
            styles={{ body: { padding: 10 } }}
          >
            {block === 'preprocess' ? (
              <>
                <div className="hint" style={{ marginBottom: 8 }}>
                  阶段：{stageLabel(data.workspace.stage)} · 数据文件{' '}
                  {data.workspace.counts.datasets ?? 0} 个 · 交接库
                  {data.workspace.has_handoff ? '已生成' : '未生成'}
                </div>
                <Table
                  size="small"
                  rowKey="split"
                  pagination={false}
                  dataSource={data.splits}
                  locale={{ emptyText: '还没有切分' }}
                  columns={[
                    {
                      title: '切分',
                      dataIndex: 'split',
                      width: 82,
                      render: (value: string) => <Tag>{value}</Tag>,
                    },
                    { title: '行数', dataIndex: 'rows', width: 84 },
                    {
                      title: '列',
                      dataIndex: 'columns',
                      render: (value: string[]) =>
                        value.length === 0 ? (
                          '—'
                        ) : (
                          <span className="mono-cell">{value.join(', ')}</span>
                        ),
                    },
                  ]}
                />
              </>
            ) : null}

            {block === 'models' ? (
              rankedModels.length === 0 ? (
                <Empty description="还没有模型" image={Empty.PRESENTED_IMAGE_SIMPLE} />
              ) : (
                <Table
                  size="small"
                  rowKey="hash"
                  pagination={rankedModels.length > 5 ? { pageSize: 5, size: 'small' } : false}
                  dataSource={rankedModels}
                  columns={[
                    {
                      title: '算法',
                      width: 210,
                      render: (_value, model) => (
                        <span>
                          <Tag color="geekblue">{model.library}</Tag>
                          {model.algorithm}
                        </span>
                      ),
                    },
                    {
                      title: '状态',
                      width: 108,
                      render: (_value, model) => (
                        <span>
                          {model.is_best ? <Tag color="green">最优</Tag> : null}
                          {model.committed ? <Tag color="blue">已提交</Tag> : null}
                          {!model.is_best && !model.committed ? <Tag>普通</Tag> : null}
                        </span>
                      ),
                    },
                    {
                      title: 'verify acc',
                      width: 96,
                      render: (_value, model) =>
                        formatMetric(model.metrics?.verify?.accuracy),
                    },
                    {
                      title: 'test acc',
                      width: 96,
                      render: (_value, model) =>
                        formatMetric(model.metrics?.test?.accuracy),
                    },
                    {
                      title: '参数',
                      render: (_value, model) => (
                        <span className="mono-cell">{summarizeParams(model.params)}</span>
                      ),
                    },
                  ]}
                />
              )
            ) : null}

            {block === 'search' ? (
              data.trials.length === 0 ? (
                <Text type="secondary">这次工作区还没有超参搜索记录。</Text>
              ) : (
                <>
                  <Space size={28} wrap style={{ marginBottom: 8 }}>
                    <Statistic title="试验数" value={data.trials.length} />
                    <Statistic
                      title="最佳得分"
                      value={bestTrial === undefined ? '—' : formatMetric(bestTrial.score)}
                    />
                    <Statistic
                      title="策略"
                      value={[...new Set(data.trials.map((trial) => trial.strategy))].join(', ')}
                      valueStyle={{ fontSize: 14 }}
                    />
                  </Space>
                  <Table<SearchTrial>
                    size="small"
                    rowKey="trial"
                    pagination={false}
                    dataSource={scoredTrials.slice(0, 8)}
                    columns={[
                      { title: 'trial', dataIndex: 'trial', width: 62 },
                      { title: '策略', dataIndex: 'strategy', width: 130 },
                      {
                        title: '得分',
                        dataIndex: 'score',
                        width: 90,
                        render: (value: number | null) => formatMetric(value),
                      },
                      {
                        title: '参数',
                        dataIndex: 'params',
                        render: (value: Record<string, unknown>) => (
                          <span className="mono-cell">{summarizeParams(value)}</span>
                        ),
                      },
                    ]}
                  />
                </>
              )
            ) : null}

            {block === 'inference' ? (
              data.inferences.length === 0 ? (
                <Text type="secondary">还没有推理记录。</Text>
              ) : (
                <Table
                  size="small"
                  rowKey={(row) => `${row.result_hash}-${row.job_id}-${row.model_hash}`}
                  pagination={false}
                  dataSource={data.inferences.slice(0, 8)}
                  columns={[
                    {
                      title: '结果哈希',
                      dataIndex: 'result_hash',
                      width: 150,
                      render: (value: string) => (
                        <span className="mono-cell">{value.slice(0, 12)}…</span>
                      ),
                    },
                    { title: '输入', dataIndex: 'input_name' },
                    { title: '行数', dataIndex: 'row_count', width: 78 },
                    {
                      title: '时间',
                      dataIndex: 'created_at',
                      width: 152,
                      render: (value: string) => formatTime(value),
                    },
                  ]}
                />
              )
            ) : null}
          </Card>
        </div>
      ))}
    </Space>
  );
}
