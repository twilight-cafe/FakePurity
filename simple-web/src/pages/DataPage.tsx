import { useCallback, useEffect, useState } from 'react';
import {
  App,
  Button,
  Empty,
  Modal,
  Popconfirm,
  Space,
  Table,
  Tag,
  Tooltip,
  Typography,
  Upload,
} from 'antd';
import { DeleteOutlined, EyeOutlined, ReloadOutlined, UploadOutlined } from '@ant-design/icons';
import type { DatasetProbe } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { useWorkspace } from './WorkspaceLayout';
import { describeError } from '../api/errors';
import { formatBytes } from '../lib/format';

const { Text } = Typography;

interface FileRow {
  name: string;
  bytes: number;
}

export default function DataPage() {
  const { workspace, reload } = useWorkspace();
  const client = useClient();
  const { message } = App.useApp();
  const [rows, setRows] = useState<FileRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ name: string; probe: DatasetProbe | null } | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const listing = await client.workspaces.files(workspace, { target: 'data' });
      setRows(
        listing.files
          .filter((file) => !file.bookkeeping)
          .map((file) => ({ name: file.name.replace(/^data\//, ''), bytes: file.bytes })),
      );
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setLoading(false);
    }
  }, [client, workspace]);

  useEffect(() => {
    void load();
  }, [load]);

  const upload = async (file: File) => {
    const allowed = ['.csv', '.tsv', '.tab', '.txt', '.json', '.jsonl', '.ndjson', '.parquet'];
    if (!allowed.some((suffix) => file.name.toLowerCase().endsWith(suffix))) {
      message.error('数据页接受 CSV、TSV、JSON、JSONL、NDJSON 与 Parquet 文件');
      return;
    }
    setUploading(true);
    try {
      const result = await client.workspaces.upload(workspace, {
        target: 'data',
        name: file.name,
        body: file,
        overwrite: true,
      });
      message.success(
        `${result.name} ${result.replaced ? '已覆盖' : '已上传'}（${formatBytes(result.bytes)}）`,
      );
      await load();
      await reload();
    } catch (failure) {
      message.error(describeError(failure));
    } finally {
      setUploading(false);
    }
  };

  const openPreview = async (name: string) => {
    setPreview({ name, probe: null });
    setPreviewError(null);
    try {
      const probe = await client.data.dataset(workspace, { name, rows: 200 });
      setPreview({ name, probe });
    } catch (failure) {
      setPreviewError(describeError(failure));
    }
  };

  const remove = async (name: string) => {
    try {
      const result = await client.workspaces.removeFile(workspace, { name });
      message.success(`已删除 ${result.name}（${formatBytes(result.bytes)}）`);
      await load();
      await reload();
    } catch (failure) {
      message.error(describeError(failure));
    }
  };

  return (
    <>
<div className="toolbar">
        <Upload
          accept=".csv,.tsv,.tab,.txt,.json,.jsonl,.ndjson,.parquet"
          multiple={false}
          showUploadList={false}
          beforeUpload={(file) => {
            void upload(file);
            return false;
          }}
        >
          <Button type="primary" icon={<UploadOutlined />} loading={uploading} data-testid="upload-csv">
            上传数据文件
          </Button>
        </Upload>
        <Button icon={<ReloadOutlined />} onClick={() => void load()} loading={loading}>
          刷新
        </Button>
        <span className="hint">同名文件会被覆盖；单次上限 64 MiB。</span>
      </div>

      {error !== null ? <Typography.Paragraph type="danger">{error}</Typography.Paragraph> : null}

      <Table<FileRow>
        size="small"
        rowKey="name"
        loading={loading}
        dataSource={rows}
        pagination={false}
        locale={{ emptyText: '还没有数据集，先上传一个 CSV' }}
        data-testid="data-table"
        columns={[
          {
            title: '文件名',
            dataIndex: 'name',
            render: (value: string) => <span className="mono">{value}</span>,
          },
          {
            title: '大小',
            dataIndex: 'bytes',
            width: 110,
            render: (value: number) => formatBytes(value),
          },
          {
            title: '格式',
            width: 80,
            render: () => <Tag>CSV</Tag>,
          },
          {
            title: '操作',
            width: 130,
            render: (_, row) => (
              <Space size={2}>
                <Tooltip title="预览列与取值">
                  <Button
                    type="text"
                    size="small"
                    icon={<EyeOutlined />}
                    aria-label={`预览 ${row.name}`}
                    onClick={() => void openPreview(row.name)}
                    data-testid={`preview-${row.name}`}
                  />
                </Tooltip>
                <Popconfirm
                  title="删除这个数据集？"
                  description="文件会从 data/ 移除，已训练模型与切分记录不受影响；此操作不可恢复。"
                  okText="删除"
                  cancelText="取消"
                  okButtonProps={{ danger: true, 'data-testid': `confirm-delete-${row.name}` }}
                  onConfirm={() => void remove(row.name)}
                >
                  <Button
                    type="text"
                    size="small"
                    danger
                    icon={<DeleteOutlined />}
                    aria-label={`删除 ${row.name}`}
                    data-testid={`delete-${row.name}`}
                  />
                </Popconfirm>
              </Space>
            ),
          },
        ]}
      />

      <Space style={{ marginTop: 12 }}>
        <Text type="secondary" style={{ fontSize: 12 }}>
          共 {rows.length} 个 CSV
        </Text>
      </Space>

      <Modal
        open={preview !== null}
        title={preview === null ? '数据集预览' : `数据集预览 · ${preview.name}`}
        onCancel={() => setPreview(null)}
        footer={null}
        width={820}
        destroyOnHidden
      >
        {previewError !== null ? (
          <Text type="danger">{previewError}</Text>
        ) : preview === null || preview.probe === null ? (
          <div style={{ padding: 24, textAlign: 'center' }}>
            <Text type="secondary">读取中…</Text>
          </div>
        ) : preview.probe.columns.length === 0 ? (
          <Empty description="这份数据集没有可读的列" />
        ) : (
          <>
            <div className="hint" style={{ marginBottom: 10 }}>
              读取 {preview.probe.rows_sampled} 行样本，下列「示例取值」来自实际数据。
            </div>
            <Table
              size="small"
              rowKey="name"
              pagination={false}
              dataSource={preview.probe.columns}
              columns={[
                {
                  title: '列',
                  dataIndex: 'name',
                  width: 160,
                  render: (value: string) => <span className="mono">{value}</span>,
                },
                {
                  title: '类型',
                  dataIndex: 'kind',
                  width: 110,
                  render: (value: string) => <Tag>{value}</Tag>,
                },
                {
                  title: '空值',
                  dataIndex: 'nulls',
                  width: 80,
                  render: (value: number) => (value === 0 ? '—' : value),
                },
                {
                  title: '示例取值',
                  dataIndex: 'distinct',
                  render: (values: string[], column) => (
                    <span className="mono" style={{ color: '#4b5563' }}>
                      {values.slice(0, 8).join(' · ')}
                      {column.distinct_truncated ? ' …' : ''}
                    </span>
                  ),
                },
              ]}
            />
          </>
        )}
      </Modal>
    </>
  );
}
