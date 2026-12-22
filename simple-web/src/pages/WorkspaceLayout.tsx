import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Breadcrumb, Button, Flex, Layout, Result, Space, Spin, Tag, Tooltip, Typography, theme } from 'antd';
import { ArrowLeftOutlined, ReloadOutlined, SettingOutlined } from '@ant-design/icons';
import { Outlet, useLocation, useNavigate, useOutletContext, useParams } from 'react-router-dom';
import type { WorkspaceContext } from 'fakedream-sdk';
import { useBackend } from '../state/BackendProvider';
import { describeError } from '../api/errors';
import { loadSettings, parseSettings, saveSettings, type SettingsDocument } from '../api/settings';
import { stageLabel } from '../lib/stage';
import { stepsFor, type StepKey } from '../components/flow';
import FlowChart from '../components/FlowChart';
import LogPanel from '../components/LogPanel';
import LlmSettingsModal from '../components/LlmSettingsModal';

const { Text } = Typography;

export interface WorkspaceOutletContext {
  workspace: string;
  context: WorkspaceContext | null;
  settings: SettingsDocument;
  reload(): Promise<void>;
  save(update: (current: SettingsDocument) => SettingsDocument): Promise<void>;
  persist(update: (current: SettingsDocument) => SettingsDocument): Promise<void>;
  openLlmSettings(): void;
  revision: number;
}

export function useWorkspace(): WorkspaceOutletContext {
  return useOutletContext<WorkspaceOutletContext>();
}

export default function WorkspaceLayout() {
  const { name = '' } = useParams();
  const { backend } = useBackend();
  const navigate = useNavigate();
  const location = useLocation();
  const { token } = theme.useToken();
  const [context, setContext] = useState<WorkspaceContext | null>(null);
  const [settings, setSettings] = useState<SettingsDocument>(() => parseSettings(null));
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [llmSettingsOpen, setLlmSettingsOpen] = useState(false);
  // The pages edit the document through ``persist``; keeping the latest value
  // in a ref lets a queued write build on the newest document, not on the
  // render-time snapshot it was scheduled from.
  const settingsRef = useRef<SettingsDocument>(parseSettings(null));
  const workspaceRef = useRef(name);
  workspaceRef.current = name;
  const writeChain = useRef<Promise<unknown>>(Promise.resolve());

  const load = useCallback(
    async (bump: boolean) => {
      if (backend === null || name.length === 0) {
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const [workspaceContext, loadedSettings] = await Promise.all([
          backend.client.workspaces.context(name),
          loadSettings(backend.client, name),
        ]);
        setContext(workspaceContext);
        settingsRef.current = loadedSettings.document;
        setSettings(loadedSettings.document);
        if (bump) {
          setRevision((value) => value + 1);
        }
      } catch (failure) {
        setError(describeError(failure));
      } finally {
        setLoading(false);
      }
    },
    [backend, name],
  );

  useEffect(() => {
    void load(false);
  }, [load]);

  const persist = useCallback(
    (update: (current: SettingsDocument) => SettingsDocument) => {
      if (backend === null) {
        return Promise.resolve();
      }
      const target = name;
      const client = backend.client;
      const run = writeChain.current.then(async () => {
        // A workspace switch unmounts the pages; never write their document
        // into the workspace they no longer belong to.
        if (workspaceRef.current !== target) {
          return;
        }
        const next = update(settingsRef.current);
        await saveSettings(client, target, next);
        settingsRef.current = next;
        setSettings(next);
      });
      writeChain.current = run.catch(() => undefined);
      return run;
    },
    [backend, name],
  );

  const save = useCallback(
    async (update: (current: SettingsDocument) => SettingsDocument) => {
      await persist(update);
      setRevision((value) => value + 1);
    },
    [persist],
  );

  const reload = useCallback(async () => {
    await load(true);
  }, [load]);

  const openLlmSettings = useCallback(() => {
    setLlmSettingsOpen(true);
  }, []);

  const searchEnabled = settings.search.enabled;
  const steps = useMemo(() => stepsFor(searchEnabled), [searchEnabled]);
  const segment = location.pathname.split('/').filter(Boolean).pop() ?? '';
  const active = (steps.find((step) => step.key === segment)?.key ?? 'data') as StepKey;

  useEffect(() => {
    if (loading || error !== null) {
      return;
    }
    if (segment === 'train' && searchEnabled) {
      navigate(`/workspaces/${encodeURIComponent(name)}/search`, { replace: true });
    }
    if (segment === 'search' && !searchEnabled) {
      navigate(`/workspaces/${encodeURIComponent(name)}/train`, { replace: true });
    }
  }, [segment, searchEnabled, loading, error, name, navigate]);

  if (backend === null) {
    return (
      <Flex align="center" justify="center" style={{ height: '100%' }}>
        <Spin />
      </Flex>
    );
  }

  if (loading && context === null) {
    return (
      <Flex align="center" justify="center" style={{ height: '100%' }}>
        <Spin size="large" />
      </Flex>
    );
  }

  if (error !== null || context === null) {
    return (
      <Flex align="center" justify="center" style={{ height: '100%', padding: 32 }}>
        <Result
          status="error"
          title="打开工作区失败"
          subTitle={error ?? '未知错误'}
          extra={
            <Button type="primary" onClick={() => navigate('/workspaces')}>
              返回工作区列表
            </Button>
          }
        />
      </Flex>
    );
  }

  const outletValue: WorkspaceOutletContext = {
    workspace: name,
    context,
    settings,
    reload,
    save,
    persist,
    openLlmSettings,
    revision,
  };

  return (
    <Layout style={{ height: '100%', background: token.colorBgLayout }}>
      <Layout.Header
        style={{
          height: 56,
          lineHeight: '56px',
          paddingInline: 16,
          background: token.colorBgContainer,
          borderBottom: `1px solid ${token.colorBorderSecondary}`,
        }}
      >
        <Flex align="center" justify="space-between" style={{ height: '100%' }}>
          <Breadcrumb
            items={[
              {
                title: (
                  <Button
                    type="link"
                    size="small"
                    icon={<ArrowLeftOutlined />}
                    onClick={() => navigate('/workspaces')}
                    data-testid="back-to-workspaces"
                  >
                    工作区
                  </Button>
                ),
              },
              {
                title: (
                  <Text strong data-testid="workspace-title">
                    {name}
                  </Text>
                ),
              },
            ]}
          />
          <Space size={10}>
            {searchEnabled ? <Tag color="geekblue">超参搜索</Tag> : null}
            <Tooltip title={context.stage.summary}>
              <Text type="secondary" style={{ fontSize: 12 }}>
                阶段：{stageLabel(context.stage.name)}
              </Text>
            </Tooltip>
            <Tooltip title="大模型设置">
              <Button
                icon={<SettingOutlined />}
                onClick={openLlmSettings}
                aria-label="设置"
                data-testid="llm-settings-open"
              />
            </Tooltip>
            <Tooltip title="刷新工作区状态">
              <Button
                icon={<ReloadOutlined />}
                onClick={() => void reload()}
                aria-label="刷新工作区状态"
              />
            </Tooltip>
          </Space>
        </Flex>
      </Layout.Header>

      <Layout>
        <Layout.Sider
          width={232}
          theme="light"
          style={{ borderRight: `1px solid ${token.colorBorderSecondary}`, padding: 12 }}
        >
          <FlowChart
            steps={steps}
            active={active}
            onSelect={(step) => navigate(`/workspaces/${encodeURIComponent(name)}/${step}`)}
          />
        </Layout.Sider>
        <Layout.Content style={{ overflow: 'auto', padding: 20 }}>
          <Outlet context={outletValue} />
        </Layout.Content>
      </Layout>

      <LlmSettingsModal open={llmSettingsOpen} onClose={() => setLlmSettingsOpen(false)} />
      <LogPanel workspace={name} />
    </Layout>
  );
}
