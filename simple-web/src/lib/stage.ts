/** Server stage names are stable identifiers; the console shows them in Chinese. */
const STAGE_LABELS: Record<string, string> = {
  empty: '空',
  'has-data': '已有数据',
  preprocessed: '已预处理',
  trained: '已训练',
  committed: '已提交',
  scored: '已推理',
};

export function stageLabel(name: string | undefined): string {
  if (name === undefined) {
    return '—';
  }
  return STAGE_LABELS[name] ?? name;
}
