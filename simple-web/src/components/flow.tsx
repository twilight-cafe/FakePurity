import type { ReactNode } from 'react';
import {
  BarChartOutlined,
  BulbOutlined,
  CheckCircleOutlined,
  DatabaseOutlined,
  FilterOutlined,
  RocketOutlined,
  SlidersOutlined,
  ExperimentOutlined,
} from '@ant-design/icons';

export type StepKey =
  | 'data'
  | 'preprocess'
  | 'train'
  | 'search'
  | 'evaluate'
  | 'infer'
  | 'results'
  | 'explain';

export interface StepDefinition {
  key: StepKey;
  title: string;
  icon: ReactNode;
}

const DATA: StepDefinition = { key: 'data', title: '数据', icon: <DatabaseOutlined /> };
const PREPROCESS: StepDefinition = {
  key: 'preprocess',
  title: '预处理',
  icon: <FilterOutlined />,
};
const TRAIN: StepDefinition = { key: 'train', title: '训练', icon: <ExperimentOutlined /> };
const SEARCH: StepDefinition = { key: 'search', title: '超参搜索', icon: <SlidersOutlined /> };
const EVALUATE: StepDefinition = {
  key: 'evaluate',
  title: '评估',
  icon: <CheckCircleOutlined />,
};
const INFER: StepDefinition = { key: 'infer', title: '推理', icon: <RocketOutlined /> };
const RESULTS: StepDefinition = {
  key: 'results',
  title: '结果展示',
  icon: <BarChartOutlined />,
};
const EXPLAIN: StepDefinition = {
  key: 'explain',
  title: '可解释性',
  icon: <BulbOutlined />,
};

/** The only structural difference between the two modes: train ↔ hyper-search. */
export function stepsFor(searchEnabled: boolean): StepDefinition[] {
  return [
    DATA,
    PREPROCESS,
    searchEnabled ? SEARCH : TRAIN,
    EVALUATE,
    INFER,
    RESULTS,
    EXPLAIN,
  ];
}
