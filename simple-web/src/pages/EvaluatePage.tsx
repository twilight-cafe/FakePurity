import { useCallback, useEffect, useState, type Key } from 'react';
import {
  Alert,
  App,
  Button,
  Popconfirm,
  Space,
  Table,
  Tag,
  Tooltip,
  Typography,
} from 'antd';
import {
  CheckCircleOutlined,
  DeleteOutlined,
  ReloadOutlined,
  TrophyOutlined,
  UndoOutlined,
} from '@ant-design/icons';
import type { ModelRow } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import { formatMetric, formatTime, summarizeParams } from '../lib/format';

const { Text } = Typography;

export default function EvaluatePage() {
  const { workspace, reload } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();
  const [models, setModels] = useState<ModelRow[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Key[]>([]);
  const [committing, setCommitting] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await client.models.list(workspace, { limit: 200 });
      // Timestamps are ISO-8601 with the same local offset, so a raw string
      // comparison orders them exactly, including the microsecond suffix.
      // localeCompare is locale-sensitive and misorders those suffixes.
      const sorted = [...page.models].sort((left, right) =>
        left.created_at < right.created_at
          ? 1
          : left.created_at > right.created_at
            ? -1
            : 0,
      );
      setModels(sorted);
      setTotal(page.count);
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setLoading(false);
    }
  }, [client, workspace]);

  useEffect(() => {
    void load();
  }, [load]);

  const commit = async (mode: 'hashes' | 'best' | 'uncommit', hashes: string[] = []) => {
    setCommitting(true);
    try {
      const result = await client.commands.commit({
        workspace,
        mode,
        ...(mode === 'best' ? {} : { model_hashes: hashes }),
      });
      message.success(result.text || (mode === 'uncommit' ? '已撤回提交' : '已提交模型'));
      setSelected([]);
      await load();
      await reload();
    } catch (failure) {
      message.error(describeError(failure));
    } finally {
      setCommitting(false);
    }
  };

  const remove = async (model: ModelRow) => {
    if (model.committed) {
      return;
    }
    try {
      await client.models.remove(workspace, model.hash);
      message.success(`已删除未保存模型 ${model.hash.slice(0, 10)}`);
      setSelected((current) => current.filter((key) => key !== model.hash));
      await load();
      await reload();
    } catch (failure) {
      message.error(describeError(failure));
    }
  };

  const selectedModels = models.filter((model) => selected.includes(model.hash));
  const committable = selectedModels.filter((model) => !model.committed);
  const withdrawable = selectedModels.filter((model) => model.committed);

  return (
    <>
<div className="toolbar">
        <Button icon={<ReloadOutlined />} onClick={() => void load()} loading={loading} data-testid="evaluate-refresh">
          刷新
        </Button>
        <span style={{ width: 8 }} />
        <Tooltip title="只提交勾选的未提交模型">
          <Button
            icon={<CheckCircleOutlined />}
            loading={committing}
            disabled={committable.length === 0 || committing}
            onClick={() => void commit('hashes', committable.map((model) => model.hash))}
            data-testid="commit-selected"
          >
            提交所选{committable.length > 0 ? `（${committable.length}）` : ''}
          </Button>
        </Tooltip>
        <Tooltip title="撤回勾选模型的提交标记">
          <Button
            icon={<UndoOutlined />}
            loading={committing}
            disabled={withdrawable.length === 0 || committing}
            onClick={() => void commit('uncommit', withdrawable.map((model) => model.hash))}
            data-testid="uncommit-selected"
          >
            撤回所选{withdrawable.length > 0 ? `（${withdrawable.length}）` : ''}
          </Button>
        </Tooltip>
        <Tooltip title="每个算法提交验证集上最好的那个模型">
          <Button
            icon={<TrophyOutlined />}
            loading={committing}
            disabled={models.length === 0 || committing}
            onClick={() => void commit('best')}
            data-testid="commit-best"
          >
            提交每算法最优
          </Button>
        </Tooltip>
        <span className="hint">提交只打标记，供推理与后续流程引用；撤回后模型回到未提交状态。</span>
      </div>

      {error !== null ? (
        <Alert type="error" showIcon message="读取模型失败" description={error} style={{ marginBottom: 12 }} />
      ) : null}

      <Table<ModelRow>
        size="small"
        rowKey="hash"
        loading={loading}
        dataSource={models}
        pagination={false}
        locale={{ emptyText: '还没有模型，先去训练或搜索' }}
        data-testid="evaluate-table"
        rowSelection={{
          selectedRowKeys: selected,
          onChange: setSelected,
        }}
        columns={[
          {
            title: '算法',
            width: 230,
            render: (_, model) => (
              <span style={{ whiteSpace: 'nowrap' }}>
                <Tag color="geekblue">{model.library}</Tag>
                {model.algorithm}
              </span>
            ),
          },
          {
            title: '参数',
            width: 380,
            render: (_, model) => (
              <Tooltip title={model.params_json}>
                <span
                  className="mono"
                  style={{
                    display: 'block',
                    maxWidth: 360,
                    color: '#4b5563',
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  {summarizeParams(model.params)}
                </span>
              </Tooltip>
            ),
          },
          {
            title: '验证集 accuracy',
            width: 140,
            render: (_, model) => formatMetric(model.metrics?.verify?.accuracy),
          },
          {
            title: 'balanced_accuracy',
            width: 165,
            render: (_, model) => formatMetric(model.metrics?.verify?.balanced_accuracy),
          },
          {
            title: 'f1_macro',
            width: 110,
            render: (_, model) => formatMetric(model.metrics?.verify?.f1_macro),
          },
          {
            title: 'log_loss',
            width: 100,
            render: (_, model) => formatMetric(model.metrics?.verify?.log_loss),
          },
          {
            title: 'roc_auc',
            width: 100,
            render: (_, model) => formatMetric(model.metrics?.verify?.roc_auc_ovr),
          },
          {
            title: '状态',
            width: 150,
            render: (_, model) => (
              <Space size={4} wrap>
                {model.is_best ? <Tag color="green">最优</Tag> : null}
                {model.committed ? <Tag color="blue" data-testid="committed-tag">已提交</Tag> : null}
                {!model.is_best && !model.committed ? <Tag>普通</Tag> : null}
              </Space>
            ),
          },
          {
            title: '操作',
            width: 80,
            render: (_, model) =>
              model.committed ? (
                <Tooltip title="先撤回提交，才能删除">
                  <Button
                    type="text"
                    disabled
                    icon={<DeleteOutlined />}
                    aria-label="已提交模型不能删除"
                  />
                </Tooltip>
              ) : (
                <Popconfirm
                  title="删除这个未保存的模型？"
                  description="模型文件与逐行评估会一起删除，此操作不可撤销。"
                  okText="删除"
                  cancelText="取消"
                  okButtonProps={{ danger: true, 'data-testid': 'confirm-delete-model' }}
                  onConfirm={() => void remove(model)}
                >
                  <Button
                    type="text"
                    danger
                    icon={<DeleteOutlined />}
                    aria-label={`删除 ${model.hash.slice(0, 10)}`}
                    data-testid="delete-model"
                  />
                </Popconfirm>
              ),
          },
          {
            title: '训练时间',
            width: 160,
            render: (_, model) => <span style={{ fontSize: 12 }}>{formatTime(model.created_at)}</span>,
          },
        ]}
      />

      <Text type="secondary" style={{ fontSize: 12 }}>
        {total} 个模型（含已提交和未保存的搜索结果/训练结果）
        {total > models.length ? `，当前显示最近 ${models.length} 个` : ''}
      </Text>
    </>
  );
}
