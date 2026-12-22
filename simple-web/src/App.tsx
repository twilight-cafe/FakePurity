import { Navigate, Route, Routes } from 'react-router-dom';
import BackendGate from './components/BackendGate';
import HomePage from './pages/HomePage';
import WorkspacesPage from './pages/WorkspacesPage';
import WorkspaceLayout from './pages/WorkspaceLayout';
import DataPage from './pages/DataPage';
import PreprocessPage from './pages/PreprocessPage';
import TrainPage from './pages/TrainPage';
import SearchPage from './pages/SearchPage';
import EvaluatePage from './pages/EvaluatePage';
import InferPage from './pages/InferPage';
import ResultsPage from './pages/ResultsPage';
import ExplainPage from './pages/ExplainPage';

export default function App() {
  return (
    <Routes>
      {/* Everything below needs a host; the gate connects once and holds the tree. */}
      <Route element={<BackendGate />}>
        <Route path="/" element={<HomePage />} />
        <Route path="/workspaces" element={<WorkspacesPage />} />
        <Route path="/workspaces/:name" element={<WorkspaceLayout />}>
          <Route index element={<Navigate to="data" replace />} />
          <Route path="data" element={<DataPage />} />
          <Route path="preprocess" element={<PreprocessPage />} />
          <Route path="train" element={<TrainPage />} />
          <Route path="search" element={<SearchPage />} />
          <Route path="evaluate" element={<EvaluatePage />} />
          <Route path="infer" element={<InferPage />} />
          <Route path="results" element={<ResultsPage />} />
          <Route path="explain" element={<ExplainPage />} />
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
