import { useCallback, useEffect, useRef, useState } from 'react';
import { App, Button, Tooltip } from 'antd';
import { StopOutlined } from '@ant-design/icons';
import type { JobRow } from 'fakedream-sdk';
import { useClient } from '../state/BackendProvider';
import { describeError } from '../api/errors';

interface Props {
  workspace: string;
  operation: string;
  testId: string;
}

/**
 * A page owns the stop control of its own task. It polls the running job of
 * that operation, so a task starts elsewhere (or the page is reopened while it
 * runs) still exposes its stop button; there is no global task panel anymore.
 */
export default function StopTaskButton({ workspace, operation, testId }: Props) {
  const client = useClient();
  const { message } = App.useApp();
  const [job, setJob] = useState<JobRow | null>(null);
  const [stopping, setStopping] = useState(false);
  const inFlight = useRef(false);

  const load = useCallback(async () => {
    if (inFlight.current) {
      return;
    }
    inFlight.current = true;
    try {
      const page = await client.jobs.list(workspace, { status: 'running', limit: 20 });
      setJob(page.jobs.find((row) => row.operation === operation) ?? null);
    } catch {
      // The stop button is best-effort; the page itself reports command errors.
    } finally {
      inFlight.current = false;
    }
  }, [client, workspace, operation]);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 500);
    return () => window.clearInterval(timer);
  }, [load]);

  const stop = async () => {
    if (job === null || stopping) {
      return;
    }
    setStopping(true);
    try {
      const result = await client.jobs.cancel(workspace, job.job_id);
      setJob(result.job);
      message.info('已请求停止当前任务');
    } catch (failure) {
      message.error(describeError(failure));
    } finally {
      setStopping(false);
    }
  };

  if (job === null) {
    return null;
  }

  return (
    <Tooltip title="停止当前流程的任务">
      <Button
        danger
        icon={<StopOutlined />}
        loading={stopping}
        disabled={job.stop_requested === true}
        onClick={() => void stop()}
        data-testid={testId}
      >
        {job.stop_requested === true ? '停止中' : '停止任务'}
      </Button>
    </Tooltip>
  );
}
