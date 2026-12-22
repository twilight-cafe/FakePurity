import React from 'react';
import ReactDOM from 'react-dom/client';
import { App as AntApp, ConfigProvider } from 'antd';
import zhCN from 'antd/locale/zh_CN';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import { BackendProvider } from './state/BackendProvider';
import './styles.css';

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(
  <React.StrictMode>
    <ConfigProvider
      locale={zhCN}
      button={{ autoInsertSpace: false }}
      theme={{
        token: {
          colorPrimary: '#1f6feb',
          borderRadius: 6,
          colorBgLayout: '#f4f5f7',
          fontFamily:
            '"Segoe UI", system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif',
        },
        components: {
          Card: { headerFontSize: 14 },
          Layout: { headerBg: '#ffffff', bodyBg: '#f4f5f7' },
        },
      }}
    >
      <AntApp>
        <BrowserRouter>
          <BackendProvider>
            <App />
          </BackendProvider>
        </BrowserRouter>
      </AntApp>
    </ConfigProvider>
  </React.StrictMode>,
);
