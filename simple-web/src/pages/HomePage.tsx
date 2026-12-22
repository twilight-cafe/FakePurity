import { useEffect, useState } from 'react';
import { Spin } from 'antd';
import { Navigate } from 'react-router-dom';
import { useClient } from '../state/BackendProvider';

/**
 * `/` is not a landing page: the console opens on the first step of the flow
 * (`data`) for the workspace that is already there.  `default` wins because the
 * host creates it on start; otherwise the first workspace in the list is used.
 */
export default function HomePage() {
  const client = useClient();
  const [names, setNames] = useState<string[] | null>(null);

  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const list = await client.workspaces.list();
        if (live) {
          setNames(list.workspaces.map((workspace) => workspace.name));
        }
      } catch {
        // The list page reports the failure itself, and it can create one.
        if (live) {
          setNames([]);
        }
      }
    })();
    return () => {
      live = false;
    };
  }, [client]);

  if (names === null) {
    return (
      <div className="gate-shell">
        <Spin size="large" />
      </div>
    );
  }

  const target = names.find((name) => name === 'default') ?? names[0];
  if (target === undefined) {
    return <Navigate to="/workspaces" replace />;
  }
  return <Navigate to={`/workspaces/${encodeURIComponent(target)}/data`} replace />;
}
