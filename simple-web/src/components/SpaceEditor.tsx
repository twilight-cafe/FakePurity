import { Checkbox, InputNumber, Select, Switch, Tag, Typography } from 'antd';
import type { JsonValue, ParameterSpec, SearchDimension } from 'fakedream-sdk';

const { Text } = Typography;

interface NumericDimension {
  min?: number;
  max?: number;
  step?: number;
  log?: boolean;
}

interface Space {
  [name: string]: SearchDimension;
}

interface Props {
  specs: ParameterSpec[];
  space: Space;
  onChange(next: Space): void;
  disabled?: boolean;
}

const INT_DEFAULT: [number, number] = [1, 128];
const FLOAT_DEFAULT: [number, number] = [1e-4, 1.0];

/**
 * Mirror the server's default range: declared bounds are safety limits, so a
 * parameter such as ``tol`` would otherwise be offered as 0..1 and waste most
 * search trials on non-converging fits.  The range is centred on the declared
 * default instead.
 */
function numericRange(spec: ParameterSpec): { min: number; max: number } {
  const integer = spec.type === 'integer';
  let low = spec.minimum ?? (integer ? INT_DEFAULT[0] : FLOAT_DEFAULT[0]);
  let high = spec.maximum ?? (integer ? INT_DEFAULT[1] : FLOAT_DEFAULT[1]);
  const center = typeof spec.default === 'number' ? spec.default : 0;
  if (center !== 0) {
    if (integer) {
      low = Math.max(low, Math.floor(center / 4) || 1);
      high = Math.min(high, Math.max(center * 4, low + 1));
    } else {
      low = Math.max(low, center / 10);
      high = Math.min(high, Math.max(center * 10, low * 2));
    }
  }
  if (!Number.isFinite(low) || !Number.isFinite(high)) {
    return { min: integer ? INT_DEFAULT[0] : FLOAT_DEFAULT[0], max: integer ? INT_DEFAULT[1] : FLOAT_DEFAULT[1] };
  }
  return integer
    ? { min: Math.trunc(low), max: Math.max(Math.trunc(low), Math.trunc(high)) }
    : { min: low, max: Math.max(low, high) };
}

function defaultDimension(spec: ParameterSpec): SearchDimension | null {
  if (Array.isArray(spec.choices) && spec.choices.length > 0) {
    return { choices: spec.choices };
  }
  if (spec.type === 'boolean') {
    return { choices: [true, false] };
  }
  if (spec.type === 'integer' || spec.type === 'number') {
    const range = numericRange(spec);
    return spec.type === 'integer'
      ? { min: range.min, max: range.max, step: 1 }
      : { min: range.min, max: range.max };
  }
  return null;
}

function choiceValues(dimension: SearchDimension): string[] | null {
  const candidate = (dimension as { choices?: unknown }).choices;
  if (!Array.isArray(candidate)) {
    return null;
  }
  return candidate.map((value) => String(value));
}

/** Declared discrete values, including the implicit boolean pair. */
function declaredChoices(spec: ParameterSpec): unknown[] {
  if (Array.isArray(spec.choices) && spec.choices.length > 0) {
    return spec.choices;
  }
  return spec.type === 'boolean' ? [true, false] : [];
}

/**
 * One row per declared parameter.  Only the parameters the user switches on are
 * sent; the rest stay at the server-derived default space.
 */
export default function SpaceEditor({ specs, space, onChange, disabled = false }: Props) {
  const update = (name: string, dimension: SearchDimension | undefined) => {
    const next: Space = { ...space };
    if (dimension === undefined) {
      delete next[name];
    } else {
      next[name] = dimension;
    }
    onChange(next);
  };

  const searchable = specs.filter((spec) => defaultDimension(spec) !== null);

  if (searchable.length === 0) {
    return <div className="hint">该算法没有可搜索的参数。</div>;
  }

  return (
    <div style={{ display: 'grid', gap: 8 }}>
      {searchable.map((spec) => {
        const dimension = space[spec.name];
        const included = dimension !== undefined;
        const choices = declaredChoices(spec);
        const dimensions = included ? choiceValues(dimension) : null;
        const numeric = (dimension ?? {}) as NumericDimension;
        return (
          <div
            key={spec.name}
            style={{
              display: 'grid',
              gridTemplateColumns: '146px 54px minmax(0, 1fr)',
              gap: 10,
              alignItems: 'center',
              padding: '6px 8px',
              border: '1px solid #eef0f3',
              borderRadius: 6,
            }}
          >
            <span style={{ fontSize: 12.5 }}>
              {spec.name}
              <Tag style={{ marginLeft: 6 }}>{spec.type}</Tag>
            </span>
            <Switch
              size="small"
              disabled={disabled}
              checked={included}
              onChange={(checked) =>
                update(spec.name, checked ? defaultDimension(spec) ?? undefined : undefined)
              }
              aria-label={`搜索 ${spec.name}`}
            />
            {!included ? (
              <Text type="secondary" style={{ fontSize: 12 }}>
                不搜索（用默认值）
              </Text>
            ) : dimensions !== null ? (
              <Select
                mode="multiple"
                disabled={disabled}
                style={{ width: '100%' }}
                value={dimensions}
                placeholder="选择要搜索的离散值"
                onChange={(values: string[]) => {
                  const selected = values.map(
                    (value) => choices.find((choice) => String(choice) === value) ?? value,
                  );
                  update(
                    spec.name,
                    selected.length > 0
                      ? { choices: selected as JsonValue[] }
                      : undefined,
                  );
                }}
                options={choices.map((choice) => ({ value: String(choice), label: String(choice) }))}
                data-testid={`search-dimension-${spec.name}`}
              />
            ) : (
              <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                <InputNumber
                  disabled={disabled}
                  placeholder="min"
                  value={numeric.min}
                  onChange={(value) => update(spec.name, { ...numeric, min: value ?? undefined })}
                  style={{ width: 96 }}
                />
                <InputNumber
                  disabled={disabled}
                  placeholder="max"
                  value={numeric.max}
                  onChange={(value) => update(spec.name, { ...numeric, max: value ?? undefined })}
                  style={{ width: 96 }}
                />
                <InputNumber
                  disabled={disabled}
                  placeholder="step"
                  value={numeric.step}
                  onChange={(value) => update(spec.name, { ...numeric, step: value ?? undefined })}
                  style={{ width: 78 }}
                />
                <Checkbox
                  disabled={disabled}
                  checked={numeric.log === true}
                  style={{ whiteSpace: 'nowrap' }}
                  onChange={(event) => update(spec.name, { ...numeric, log: event.target.checked })}
                >
                  对数
                </Checkbox>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
