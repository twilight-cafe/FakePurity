import { useCallback, useEffect, useState } from 'react';
import {
  Alert,
  App,
  Avatar,
  Button,
  Card,
  Col,
  Empty,
  Flex,
  Input,
  Layout,
  Modal,
  Popconfirm,
  Row,
  Space,
  Spin,
  Tag,
  Tooltip,
  Typography,
  theme,
} from 'antd';
import {
  CopyOutlined,
  DeleteOutlined,
  PlusOutlined,
  SettingOutlined,
  FolderOpenOutlined,
  ReloadOutlined,
  ThunderboltFilled,
} from '@ant-design/icons';
import { Navigate, useNavigate } from 'react-router-dom';
import type { WorkspaceSummary } from 'fakedream-sdk';
import { useBackend } from '../state/BackendProvider';
import { describeError } from '../api/errors';
import WorkspaceSettingsModal from './WorkspaceSettingsModal';

const { Text } = Typography;

const NAME_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

const AVATAR_PALETTE = [
  { bg: '#eef3ff', fg: '#1d4ed8' },
  { bg: '#e9f8f2', fg: '#0b7a5b' },
  { bg: '#fff4ec', fg: '#b54708' },
  { bg: '#f6f0ff', fg: '#6d28d9' },
  { bg: '#fdf0f5', fg: '#a1144c' },
  { bg: '#eef7fb', fg: '#0e7090' },
];

const avatarOf = (name: string) => {
  let sum = 0;
  for (const character of name) {
    sum += character.codePointAt(0) ?? 0;
  }
  return AVATAR_PALETTE[sum % AVATAR_PALETTE.length];
};

export default function WorkspacesPage() {
  const { backend } = useBackend();
  const { token } = theme.useToken();
  const { message } = App.useApp();
  const navigate = useNavigate();
  const [workspaces, setWorkspaces] = useState<WorkspaceSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [settingsFor, setSettingsFor] = useState<string | null>(null);

  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState('');
  const [newDescription, setNewDescription] = useState('');
  const [createError, setCreateError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const [copyFrom, setCopyFrom] = useState<string | null>(null);
  const [copyName, setCopyName] = useState('');
  const [copyDescription, setCopyDescription] = useState('');
  const [copyError, setCopyError] = useState<string | null>(null);
  const [copying, setCopying] = useState(false);

  const load = useCallback(async () => {
    if (backend === null) {
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const list = await backend.client.workspaces.list();
      setWorkspaces(list.workspaces);
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setLoading(false);
    }
  }, [backend]);

  useEffect(() => {
    void load();
  }, [load]);

  if (backend === null) {
    return <Navigate to="/" replace />;
  }

  const openCreate = () => {
    setNewName('');
    setNewDescription('');
    setCreateError(null);
    setCreating(true);
  };

  const create = async () => {
    const name = newName.trim();
    if (!NAME_PATTERN.test(name)) {
      setCreateError('名称只能包含字母、数字、下划线与连字符，长度 1–64。');
      return;
    }
    setSaving(true);
    setCreateError(null);
    try {
      await backend.client.workspaces.create({
        name,
        description: newDescription.trim() || undefined,
      });
      setCreating(false);
      message.success(`已创建 ${name}`);
      await load();
    } catch (failure) {
      setCreateError(describeError(failure));
    } finally {
      setSaving(false);
    }
  };

  const remove = async (name: string) => {
    try {
      const result = await backend.client.workspaces.remove(name, { force: true });
      message.success(`已删除 ${result.name}（${result.files_removed} 个文件）`);
      await load();
    } catch (failure) {
      message.error(describeError(failure));
    }
  };

  const openCopy = (name: string) => {
    const suffix = '-copy';
    setCopyFrom(name);
    setCopyName(`${name.slice(0, 64 - suffix.length)}${suffix}`);
    setCopyDescription('');
    setCopyError(null);
  };

  const copy = async () => {
    if (copyFrom === null) {
      return;
    }
    const name = copyName.trim();
    if (!NAME_PATTERN.test(name)) {
      setCopyError('名称只能包含字母、数字、下划线与连字符，长度 1–64。');
      return;
    }
    if (name === copyFrom) {
      setCopyError('目标名称不能和源工作区相同。');
      return;
    }
    setCopying(true);
    setCopyError(null);
    try {
      const result = await backend.client.workspaces.copy({
        name: copyFrom,
        target: name,
        description: copyDescription.trim() || undefined,
      });
      message.success(`已复制 ${copyFrom} → ${result.name}`);
      setCopyFrom(null);
      await load();
    } catch (failure) {
      setCopyError(describeError(failure));
    } finally {
      setCopying(false);
    }
  };

  return (
    <Layout style={{ minHeight: '100%', background: token.colorBgLayout }}>
      <Layout.Header
        style={{
          height: 56,
          lineHeight: '56px',
          paddingInline: 20,
          background: token.colorBgContainer,
          borderBottom: `1px solid ${token.colorBorderSecondary}`,
        }}
      >
        <Flex align="center" style={{ height: '100%' }} gap={12}>
          <Space size={8}>
            <ThunderboltFilled style={{ color: token.colorPrimary, fontSize: 18 }} />
            <Text strong style={{ fontSize: 15 }}>
              FakeDream
            </Text>
          </Space>
          <Tag color="blue" style={{ marginInlineStart: 4 }}>
            Python 后端
          </Tag>
          <Text type="secondary" style={{ fontSize: 12, fontFamily: token.fontFamilyCode }}>
            {backend.label}
          </Text>
          <span style={{ flex: 1 }} />
          <Tooltip title="重新读取工作区列表">
            <Button
              icon={<ReloadOutlined />}
              onClick={() => void load()}
              loading={loading}
              aria-label="刷新工作区"
            />
          </Tooltip>
        </Flex>
      </Layout.Header>

      <Layout.Content style={{ padding: 24 }}>
        <div className="toolbar">
          <Button
            type="primary"
            icon={<PlusOutlined />}
            onClick={openCreate}
            data-testid="create-workspace"
          >
            新建工作区
          </Button>
        </div>

        {error !== null ? (
          <Alert
            type="error"
            showIcon
            message="读取工作区失败"
            description={error}
            style={{ marginBottom: 16 }}
          />
        ) : null}

        {loading && workspaces.length === 0 ? (
          <Flex align="center" justify="center" style={{ padding: 56 }}>
            <Spin />
          </Flex>
        ) : workspaces.length === 0 ? (
          <Empty description="这个后端还没有工作区" />
        ) : (
          <Row gutter={[16, 16]} data-testid="workspace-grid">
            {workspaces.map((workspace) => {
              const palette = avatarOf(workspace.name);
              return (
                <Col key={workspace.name} xs={24} sm={12} lg={8} xl={6}>
                  <Card
                    hoverable
                    data-testid={`workspace-card-${workspace.name}`}
                    title={
                      <Space size={10}>
                        <Avatar
                          shape="square"
                          size={32}
                          style={{ background: palette.bg, color: palette.fg, fontWeight: 600 }}
                        >
                          {workspace.name.slice(0, 1).toUpperCase()}
                        </Avatar>
                        <Text strong style={{ fontSize: 14 }}>
                          {workspace.name}
                        </Text>
                      </Space>
                    }
                    extra={
                      <Popconfirm
                        title={`删除 ${workspace.name}？`}
                        description="数据、切分、模型与推理记录会一并删除，且不可恢复。"
                        okText="删除"
                        cancelText="取消"
                        okButtonProps={{
                          danger: true,
                          'data-testid': `confirm-remove-workspace-${workspace.name}`,
                        }}
                        onConfirm={() => void remove(workspace.name)}
                      >
                        <Tooltip title="删除工作区">
                          <Button
                            type="text"
                            danger
                            size="small"
                            icon={<DeleteOutlined />}
                            aria-label={`删除 ${workspace.name}`}
                            data-testid={`workspace-delete-${workspace.name}`}
                          />
                        </Tooltip>
                      </Popconfirm>
                    }
                    actions={[
                      <Button
                        key="settings"
                        type="text"
                        icon={<SettingOutlined />}
                        aria-label={`设置 ${workspace.name}`}
                        onClick={() => setSettingsFor(workspace.name)}
                        data-testid={`workspace-settings-${workspace.name}`}
                      >
                        设置
                      </Button>,
                      <Button
                        key="copy"
                        type="text"
                        icon={<CopyOutlined />}
                        aria-label={`复制 ${workspace.name}`}
                        onClick={() => openCopy(workspace.name)}
                        data-testid={`workspace-copy-${workspace.name}`}
                      >
                        复制
                      </Button>,
                      <Button
                        key="enter"
                        type="primary"
                        size="small"
                        icon={<FolderOpenOutlined />}
                        onClick={() =>
                          navigate(`/workspaces/${encodeURIComponent(workspace.name)}/data`)
                        }
                        data-testid={`workspace-enter-${workspace.name}`}
                      >
                        进入
                      </Button>,
                    ]}
                  >
                    <Text type="secondary" ellipsis style={{ fontSize: 12 }}>
                      {workspace.description || '—'}
                    </Text>
                  </Card>
                </Col>
              );
            })}
          </Row>
        )}

        <Flex justify="flex-end" style={{ marginTop: 16 }}>
          <Text type="secondary" style={{ fontSize: 12 }}>
            共 {workspaces.length} 个工作区
          </Text>
        </Flex>
      </Layout.Content>

      <WorkspaceSettingsModal workspace={settingsFor} onClose={() => setSettingsFor(null)} />

      <Modal
        open={creating}
        title="新建工作区"
        onCancel={() => setCreating(false)}
        onOk={() => void create()}
        okText="创建"
        cancelText="取消"
        confirmLoading={saving}
        okButtonProps={{ 'data-testid': 'create-workspace-ok' }}
        cancelButtonProps={{ 'data-testid': 'create-workspace-cancel' }}
        width={520}
        destroyOnHidden
      >
        <Flex vertical gap={16} style={{ marginTop: 8 }}>
          <div>
            <Text strong style={{ fontSize: 12 }}>
              名称
            </Text>
            <Input
              id="new-workspace-name"
              value={newName}
              onChange={(event) => setNewName(event.target.value)}
              onPressEnter={() => void create()}
              placeholder="例如 research-01"
              data-testid="new-workspace-name"
              autoFocus
              style={{ marginTop: 4 }}
            />
            <Text type="secondary" style={{ fontSize: 12 }}>
              字母、数字、下划线与连字符，1–64 个字符。
            </Text>
          </div>
          <div>
            <Text strong style={{ fontSize: 12 }}>
              描述
            </Text>
            <Input
              id="new-workspace-description"
              value={newDescription}
              onChange={(event) => setNewDescription(event.target.value)}
              placeholder="可选"
              data-testid="new-workspace-description"
              style={{ marginTop: 4 }}
            />
          </div>
          {createError !== null ? <Text type="danger">{createError}</Text> : null}
        </Flex>
      </Modal>

      <Modal
        open={copyFrom !== null}
        title={copyFrom === null ? '复制工作区' : `复制工作区 · ${copyFrom}`}
        onCancel={() => setCopyFrom(null)}
        onOk={() => void copy()}
        okText="复制"
        cancelText="取消"
        confirmLoading={copying}
        okButtonProps={{ 'data-testid': 'copy-workspace-ok' }}
        cancelButtonProps={{ 'data-testid': 'copy-workspace-cancel' }}
        width={520}
        destroyOnHidden
      >
        <Flex vertical gap={16} style={{ marginTop: 8 }}>
          <div>
            <Text strong style={{ fontSize: 12 }}>
              新名称
            </Text>
            <Input
              id="copy-workspace-name"
              value={copyName}
              onChange={(event) => setCopyName(event.target.value)}
              onPressEnter={() => void copy()}
              placeholder="例如 research-01-copy"
              data-testid="copy-workspace-name"
              autoFocus
              style={{ marginTop: 4 }}
            />
            <Text type="secondary" style={{ fontSize: 12 }}>
              字母、数字、下划线与连字符，1–64 个字符；目标工作区不能已存在。
            </Text>
          </div>
          <div>
            <Text strong style={{ fontSize: 12 }}>
              描述
            </Text>
            <Input
              id="copy-workspace-description"
              value={copyDescription}
              onChange={(event) => setCopyDescription(event.target.value)}
              placeholder="留空则沿用源工作区描述"
              data-testid="copy-workspace-description"
              style={{ marginTop: 4 }}
            />
          </div>
          <Text type="secondary" style={{ fontSize: 12 }}>
            数据集、预处理交接库、模型、评估、推理记录、脚本、运行日志与工作区设置都会复制到新目录；
            源工作区保持不变。
          </Text>
          {copyError !== null ? <Text type="danger">{copyError}</Text> : null}
        </Flex>
      </Modal>
    </Layout>
  );
}
