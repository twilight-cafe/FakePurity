import { useCallback, useEffect, useState } from 'react';
import { App, Modal, Switch, Typography } from 'antd';
import { SlidersOutlined } from '@ant-design/icons';
import { useClient } from '../state/BackendProvider';
import { describeError } from '../api/errors';
import {
  isSessionOnlySettings,
  loadSettings,
  saveSettings,
  type SettingsDocument,
} from '../api/settings';

const { Text, Paragraph } = Typography;

interface Props {
  workspace: string | null;
  onClose(): void;
}

/**
 * Workspace scoped settings.  The server stores the document verbatim, so the
 * modal edits one key (`search.enabled`) and writes the rest back untouched.
 */
export default function WorkspaceSettingsModal({ workspace, onClose }: Props) {
  const client = useClient();
  const { message } = App.useApp();
  const [document, setDocument] = useState<SettingsDocument | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [loading, setLoading] = useState(false);
  const [sessionOnly, setSessionOnly] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (workspace === null) {
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const loaded = await loadSettings(client, workspace);
      setDocument(loaded.document);
      setEnabled(loaded.document.search.enabled);
      setSessionOnly(isSessionOnlySettings(client));
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setLoading(false);
    }
  }, [client, workspace]);

  useEffect(() => {
    if (workspace !== null) {
      void load();
    } else {
      setDocument(null);
    }
  }, [workspace, load]);

  const save = async () => {
    if (document === null || workspace === null) {
      return;
    }
    setSaving(true);
    try {
      const next: SettingsDocument = {
        ...document,
        search: { ...document.search, enabled },
      };
      await saveSettings(client, workspace, next);
      message.success('工作区设置已保存');
      onClose();
    } catch (failure) {
      message.error(describeError(failure));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      open={workspace !== null}
      title={workspace === null ? '工作区设置' : `工作区设置 · ${workspace}`}
      onCancel={onClose}
      okText="保存"
      cancelText="取消"
      confirmLoading={saving}
      onOk={() => void save()}
      okButtonProps={{ disabled: loading || document === null, 'data-testid': 'settings-save' }}
      destroyOnHidden
      width={560}
    >
      <div style={{ paddingTop: 6 }}>
        <div className="settings-block">
          <div className="settings-block-title">执行模式</div>
          <div className="settings-row">
            <SlidersOutlined className="settings-icon" />
            <div style={{ flex: 1, minWidth: 0 }}>
              <Text strong>开启超参搜索</Text>
              <Paragraph type="secondary" style={{ margin: '3px 0 0', fontSize: 12.5 }}>
                流程用「超参搜索」替换「训练」，评估页只保留每个算法的最优模型。
              </Paragraph>
            </div>
            <Switch
              checked={enabled}
              onChange={setEnabled}
              data-testid="search-toggle"
              aria-label="开启超参搜索"
            />
          </div>
        </div>

        <div className="settings-note">
          搜索的算法、空间与预算在「超参搜索」页填写；关闭后流程回到「训练」，历史模型与搜索结果不受影响。
        </div>

        {error !== null ? <Text type="danger">{error}</Text> : null}
        {loading ? <Text type="secondary">正在读取服务端设置…</Text> : null}
        {!loading && document !== null && document.search.enabled !== enabled ? (
          <div className="settings-note">保存后立即生效，重新进入工作区即可看到新的流程。</div>
        ) : null}
        {sessionOnly ? (
          <div className="settings-note">当前后端没有 settings 命令，本次设置仅在当前页面会话内生效。</div>
        ) : null}
      </div>
    </Modal>
  );
}
