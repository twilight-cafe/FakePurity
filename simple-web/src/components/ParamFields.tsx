import { useState } from 'react';
import { Button, Input, InputNumber, Select, Space, Switch } from 'antd';
import { DeleteOutlined, PlusOutlined } from '@ant-design/icons';
import type { ParameterSpec } from 'fakedream-sdk';

export type ParameterValues = Record<string, unknown>;

export function defaultsFor(specs: ParameterSpec[]): ParameterValues {
  const values: ParameterValues = {};
  for (const spec of specs) {
    if (spec.default !== undefined && spec.default !== null) {
      values[spec.name] = spec.default;
      continue;
    }
    if (spec.type === 'boolean') {
      values[spec.name] = false;
    } else if (spec.type === 'string-list') {
      values[spec.name] = [];
    }
  }
  return values;
}

/** Keeps a value in the shape the command expects, dropping untouched blanks. */
export function compactParameters(
  specs: ParameterSpec[],
  values: ParameterValues,
): ParameterValues {
  const payload: ParameterValues = {};
  for (const spec of specs) {
    const value = values[spec.name];
    if (value === undefined || value === null || value === '') {
      continue;
    }
    if (Array.isArray(value) && value.length === 0) {
      continue;
    }
    payload[spec.name] = value;
  }
  return payload;
}

export function isMissing(spec: ParameterSpec, value: unknown): boolean {
  if (!spec.required) {
    return false;
  }
  if (value === undefined || value === null) {
    return true;
  }
  if (typeof value === 'string') {
    return value.trim().length === 0;
  }
  if (Array.isArray(value)) {
    return value.length === 0;
  }
  return false;
}

const COLUMN_LIST_PARAMS = new Set(['columns', 'subset', 'by']);
const COLUMN_MAPPING_PARAMS = new Set(['mapping', 'strategies', 'constants']);
// `periods` accepts these names or custom numeric periods, so it stays a tags
// field but gets useful suggestions instead of unrelated column names.
const PERIOD_SUGGESTIONS = ['weekday', 'day', 'month', 'year', 'hour'];

function columnOptions(suggestions: string[], current: string[]): string[] {
  return [...new Set([...suggestions, ...current])];
}

interface Props {
  specs: ParameterSpec[];
  values: ParameterValues;
  onChange(next: ParameterValues): void;
  disabled?: boolean;
  suggestions?: string[];
}

/**
 * Renders whatever the catalog declares.  No parameter names are hard-coded,
 * so a new algorithm or preprocessing step shows up without touching the UI.
 */
export default function ParamFields({
  specs,
  values,
  onChange,
  disabled = false,
  suggestions = [],
}: Props) {
  const set = (name: string, value: unknown) => onChange({ ...values, [name]: value });

  if (specs.length === 0) {
    return <div className="hint">该步骤没有参数。</div>;
  }

  return (
    <div style={{ display: 'grid', gap: 10 }}>
      {specs.map((spec) => (
        <div
          key={spec.name}
          style={{ display: 'grid', gridTemplateColumns: '150px minmax(0, 1fr)', gap: 12, alignItems: 'start' }}
        >
          <label
            htmlFor={`param-${spec.name}`}
            style={{ fontSize: 12.5, paddingTop: 5, color: '#2f3742', wordBreak: 'break-all' }}
            title={spec.description}
          >
            {spec.name}
            {spec.required ? <span style={{ color: '#b42318' }}> *</span> : null}
          </label>
          <div>
            {renderControl(spec, values[spec.name], (value) => set(spec.name, value), disabled, suggestions)}
            {spec.description ? (
              <div className="hint" style={{ marginTop: 2 }}>
                {spec.description}
              </div>
            ) : null}
          </div>
        </div>
      ))}
    </div>
  );
}

function renderControl(
  spec: ParameterSpec,
  value: unknown,
  setValue: (value: unknown) => void,
  disabled: boolean,
  suggestions: string[],
) {
  if (
    Array.isArray(spec.choices) &&
    spec.choices.length > 0 &&
    spec.type !== 'string-list'
  ) {
    return (
      <Select
        id={`param-${spec.name}`}
        disabled={disabled}
        value={
          value === undefined
            ? undefined
            : String(spec.aliases?.[String(value)] ?? value)
        }
        style={{ width: '100%' }}
        onChange={setValue}
        options={spec.choices.map((choice) => ({ value: String(choice), label: String(choice) }))}
      />
    );
  }
  switch (spec.type) {
    case 'boolean':
      return (
        <Switch
          id={`param-${spec.name}`}
          disabled={disabled}
          checked={value === true}
          onChange={setValue}
        />
      );
    case 'integer':
    case 'number':
      return (
        <InputNumber
          id={`param-${spec.name}`}
          disabled={disabled}
          style={{ width: '100%' }}
          value={typeof value === 'number' ? value : undefined}
          min={spec.minimum}
          max={spec.maximum}
          step={spec.type === 'integer' ? 1 : 0.1}
          onChange={(next) => setValue(typeof next === 'number' ? next : undefined)}
        />
      );
    case 'string-list': {
      const current = Array.isArray(value)
        ? (value as string[]).map((item) => spec.aliases?.[item] ?? item)
        : [];
      if (Array.isArray(spec.choices) && spec.choices.length > 0) {
        return (
          <Select
            id={`param-${spec.name}`}
            mode="multiple"
            disabled={disabled}
            style={{ width: '100%' }}
            value={current}
            onChange={setValue}
            placeholder="从可选值中选择"
            options={spec.choices.map((choice) => ({
              value: String(choice),
              label: String(choice),
            }))}
          />
        );
      }
      if (COLUMN_LIST_PARAMS.has(spec.name)) {
        return (
          <Select
            id={`param-${spec.name}`}
            mode="multiple"
            disabled={disabled}
            style={{ width: '100%' }}
            value={current}
            onChange={setValue}
            placeholder="从列名中选择"
            options={columnOptions(suggestions, current).map((name) => ({
              value: name,
              label: name,
            }))}
          />
        );
      }
      const options =
        spec.name === 'periods'
          ? [...new Set([...PERIOD_SUGGESTIONS, ...current])]
          : columnOptions(suggestions, current);
      return (
        <Select
          id={`param-${spec.name}`}
          mode="tags"
          disabled={disabled}
          style={{ width: '100%' }}
          value={current}
          onChange={setValue}
          placeholder="选择或输入后回车"
          tokenSeparators={[',']}
          options={options.map((name) => ({ value: name, label: name }))}
        />
      );
    }
    case 'json':
      if (COLUMN_MAPPING_PARAMS.has(spec.name)) {
        return (
          <ColumnMappingField
            id={`param-${spec.name}`}
            disabled={disabled}
            value={value}
            suggestions={suggestions}
            onChange={setValue}
          />
        );
      }
      return (
        <JsonField
          id={`param-${spec.name}`}
          disabled={disabled}
          value={value}
          onChange={setValue}
        />
      );
    default:
      if (spec.name === 'column') {
        const current = typeof value === 'string' && value.length > 0 ? [value] : [];
        return (
          <Select
            id={`param-${spec.name}`}
            showSearch
            disabled={disabled}
            style={{ width: '100%' }}
            value={typeof value === 'string' ? value : undefined}
            options={columnOptions(suggestions, current).map((name) => ({
              value: name,
              label: name,
            }))}
            onChange={(next) => setValue(next)}
            placeholder="选择列名"
          />
        );
      }
      return (
        <Input
          id={`param-${spec.name}`}
          disabled={disabled}
          value={typeof value === 'string' ? value : ''}
          onChange={(event) => setValue(event.target.value)}
          placeholder={spec.default === undefined ? '' : String(spec.default)}
        />
      );
  }
}

interface ColumnMappingFieldProps {
  id: string;
  value: unknown;
  disabled: boolean;
  suggestions: string[];
  onChange(value: unknown): void;
}

/** A column-to-value object edited as rows; every key is a column dropdown. */
function ColumnMappingField({
  id,
  value,
  disabled,
  suggestions,
  onChange,
}: ColumnMappingFieldProps) {
  const entries =
    typeof value === 'object' && value !== null && !Array.isArray(value)
      ? Object.entries(value as Record<string, unknown>).map(([key, entry]) => ({
          key,
          value: String(entry ?? ''),
        }))
      : [];
  const commit = (rows: Array<{ key: string; value: string }>) => {
    onChange(Object.fromEntries(rows.map((row) => [row.key, row.value])));
  };
  return (
    <div id={id} style={{ display: 'grid', gap: 6 }}>
      {entries.map((entry, index) => (
        <Space.Compact key={`${entry.key}-${index}`} style={{ width: '100%' }}>
          <Select
            showSearch
            disabled={disabled}
            style={{ width: '48%' }}
            value={entry.key || undefined}
            placeholder="选择列名"
            options={columnOptions(suggestions, entries.map((row) => row.key)).map((name) => ({
              value: name,
              label: name,
            }))}
            onChange={(key) =>
              commit(
                entries.map((row, position) =>
                  position === index ? { ...row, key } : row,
                ),
              )
            }
          />
          <Input
            disabled={disabled}
            style={{ width: '42%' }}
            value={entry.value}
            placeholder="值"
            onChange={(event) =>
              commit(
                entries.map((row, position) =>
                  position === index ? { ...row, value: event.target.value } : row,
                ),
              )
            }
          />
          <Button
            type="text"
            danger
            disabled={disabled}
            icon={<DeleteOutlined />}
            aria-label={`删除映射 ${index + 1}`}
            onClick={() => commit(entries.filter((_row, position) => position !== index))}
          />
        </Space.Compact>
      ))}
      <Button
        size="small"
        icon={<PlusOutlined />}
        disabled={disabled}
        onClick={() => commit([...entries, { key: '', value: '' }])}
      >
        添加映射
      </Button>
    </div>
  );
}

interface JsonFieldProps {
  id: string;
  value: unknown;
  disabled: boolean;
  onChange(value: unknown): void;
}

/** A JSON object is edited as text but kept as an object in the request. */
function JsonField({ id, value, disabled, onChange }: JsonFieldProps) {
  const [text, setText] = useState(() => format(value));
  const [valid, setValid] = useState(true);

  return (
    <div>
      <Input.TextArea
        id={id}
        className="code-area"
        disabled={disabled}
        rows={3}
        value={text}
        status={valid ? undefined : 'error'}
        onChange={(event) => {
          const next = event.target.value;
          setText(next);
          try {
            onChange(next.trim() === '' ? undefined : JSON.parse(next));
            setValid(true);
          } catch {
            setValid(false);
          }
        }}
      />
      {!valid ? <div className="hint" style={{ color: '#b42318' }}>JSON 格式不正确，未生效</div> : null}
    </div>
  );
}

function format(value: unknown): string {
  if (value === undefined || value === null) {
    return '';
  }
  if (typeof value === 'string') {
    return value;
  }
  return JSON.stringify(value, null, 2);
}
