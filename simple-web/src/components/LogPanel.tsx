import { useCallback, useEffect, useRef, useState } from 'react';
import { Badge, Button, Card, Flex, Typography, theme } from 'antd';
import { ClearOutlined } from '@ant-design/icons';
import type { FakeDreamEvent } from 'fakedream-sdk';
import { useBackend } from '../state/BackendProvider';
import { clockTime } from '../lib/format';
import { describeError } from '../api/errors';
import { subscribeLlmLogs } from '../llm/log';

const { Text } = Typography;

type Level = 'info' | 'warning' | 'error' | 'result' | 'progress';

interface LogLine {
  id: number;
  time: string;
  level: Level;
  text: string;
}

const MAX_LINES = 400;

/** antd Typography types, so a level reads the same everywhere. */
const TYPE_OF: Record<Level, 'secondary' | 'warning' | 'danger' | 'success'> = {
  info: 'secondary',
  progress: 'secondary',
  warning: 'warning',
  error: 'danger',
  result: 'success',
};

function levelOf(raw: string): Level {
  switch (raw.toLowerCase()) {
    case 'warning':
    case 'warn':
      return 'warning';
    case 'error':
    case 'critical':
    case 'fatal':
      return 'error';
    default:
      return 'info';
  }
}

/** Live task output: the Python host streams NDJSON events. */
export default function LogPanel({ workspace }: { workspace: string }) {
  const { backend } = useBackend();
  const { token } = theme.useToken();
  const [lines, setLines] = useState<LogLine[]>([]);
  const [status, setStatus] = useState<'live' | 'closed'>('live');
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const counter = useRef(0);

  const append = useCallback((level: Level, text: string) => {
    counter.current += 1;
    const line: LogLine = { id: counter.current, time: clockTime(), level, text };
    setLines((previous) => [...previous, line].slice(-MAX_LINES));
  }, []);

  useEffect(() => {
    if (backend === null) {
      return;
    }
    setStatus('live');
    const subscription = backend.client.events.subscribe({
      onEvent: (event: FakeDreamEvent) => {
        if (event.event === 'ready') {
          append('info', '事件流已连接');
          return;
        }
        if (event.event === 'log') {
          append(levelOf(event.level), event.message);
          return;
        }
        if (event.event === 'progress') {
          const suffix = event.message ? ` · ${event.message}` : '';
          append('progress', `${event.stage} ${event.current}/${event.total}${suffix}`);
          return;
        }
        if (event.event === 'result') {
          const failure = event.error ? `：${event.error.message}` : '';
          append(event.ok ? 'result' : 'error', `${event.command} ${event.ok ? '完成' : '失败'}${failure}`);
        }
      },
      onError: (error) => {
        setStatus('closed');
        append('error', `事件流中断：${describeError(error)}`);
      },
      onClose: () => setStatus('closed'),
    });
    return () => {
      subscription.close();
    };
  }, [backend, workspace, append]);

  useEffect(() => {
    const body = bodyRef.current;
    if (body !== null) {
      body.scrollTop = body.scrollHeight;
    }
  }, [lines]);

  // The explainability page streams its LLM phases through the same console.
  useEffect(
    () =>
      subscribeLlmLogs((entry) => {
        append(entry.level, `[大模型] ${entry.message}`);
      }),
    [append],
  );

  return (
    <Card
      size="small"
      style={{ borderTop: `1px solid ${token.colorBorderSecondary}`, borderRadius: 0 }}
      styles={{ body: { padding: 0 } }}
      title={
        <Flex align="center" gap={10}>
          <span>实时日志</span>
          <Badge
            status={status === 'live' ? 'processing' : 'default'}
            text={<Text type="secondary">{status === 'live' ? '事件流已连接' : '事件流已断开'}</Text>}
          />
        </Flex>
      }
      extra={
        <Flex align="center" gap={8}>
          <Text type="secondary" style={{ fontSize: 12 }}>
            {lines.length} 行
          </Text>
          <Button
            size="small"
            type="text"
            icon={<ClearOutlined />}
            onClick={() => setLines([])}
            data-testid="log-clear"
          >
            清空
          </Button>
        </Flex>
      }
    >
      <div
        ref={bodyRef}
        data-testid="log-body"
        style={{
          height: 168,
          overflow: 'auto',
          padding: '8px 14px',
          background: token.colorFillQuaternary,
          fontFamily: token.fontFamilyCode,
          fontSize: 12,
        }}
      >
        {lines.length === 0 ? (
          <Text type="secondary">等待任务输出…</Text>
        ) : (
          lines.map((line) => (
            <div key={line.id} style={{ display: 'flex', gap: 10, lineHeight: '20px' }}>
              <Text type="secondary" style={{ fontFamily: token.fontFamilyCode, fontSize: 12 }}>
                {line.time}
              </Text>
              <Text type={TYPE_OF[line.level]} style={{ fontFamily: token.fontFamilyCode, fontSize: 12 }}>
                {line.text}
              </Text>
            </div>
          ))
        )}
      </div>
    </Card>
  );
}
