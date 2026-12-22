import { Button, Result, Spin } from 'antd';
import { Outlet } from 'react-router-dom';
import { useBackend } from '../state/BackendProvider';

/**
 * Holds the route tree until the console has a host.  There is no address field
 * on purpose: the launcher starts the host before it opens this page, so a
 * failure means the host is gone and the page offers a retry, nothing else.
 */
export default function BackendGate() {
  const { backend, status, address, error, retry } = useBackend();

  if (backend !== null) {
    return <Outlet />;
  }

  if (status === 'connecting') {
    return (
      <div className="gate-shell" data-testid="backend-connecting">
        <Spin size="large" />
        <p className="gate-hint">正在连接 {address} …</p>
      </div>
    );
  }

  return (
    <div className="gate-shell" data-testid="backend-error">
      <Result
        status="error"
        title="连不上本机后端"
        subTitle={`${address} 没有响应。用仓库根目录的 python launch.py 启动宿主与控制台，然后刷新本页。`}
        extra={
          <Button type="primary" onClick={retry} data-testid="backend-retry">
            重试
          </Button>
        }
      >
        <div className="gate-detail">{error}</div>
      </Result>
    </div>
  );
}
