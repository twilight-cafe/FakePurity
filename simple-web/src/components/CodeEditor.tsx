import { useMemo, useRef } from 'react';

interface Props {
  id?: string;
  value: string;
  onChange(value: string): void;
  disabled?: boolean;
  height?: number;
  placeholder?: string;
}

const KEYWORDS = new Set([
  'and',
  'as',
  'assert',
  'async',
  'await',
  'break',
  'class',
  'continue',
  'def',
  'del',
  'elif',
  'else',
  'except',
  'False',
  'finally',
  'for',
  'from',
  'global',
  'if',
  'import',
  'in',
  'is',
  'lambda',
  'None',
  'nonlocal',
  'not',
  'or',
  'pass',
  'raise',
  'return',
  'True',
  'try',
  'while',
  'with',
  'yield',
]);

const TOKEN = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#[^\n]*|\b[A-Za-z_][A-Za-z0-9_]*\b|\b\d+(?:\.\d+)?\b)/g;

function escape(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function highlight(source: string): string {
  let output = '';
  let cursor = 0;
  for (const match of source.matchAll(TOKEN)) {
    const token = match[0];
    const start = match.index ?? 0;
    output += escape(source.slice(cursor, start));
    const className = token.startsWith('#')
      ? 'token-comment'
      : token.startsWith('"') || token.startsWith("'")
        ? 'token-string'
        : /^\d/.test(token)
          ? 'token-number'
          : KEYWORDS.has(token)
            ? 'token-keyword'
            : '';
    output += className
      ? `<span class="${className}">${escape(token)}</span>`
      : escape(token);
    cursor = start + token.length;
  }
  output += escape(source.slice(cursor));
  return output;
}

/**
 * A lightweight code input: line numbers, Python highlighting and a real
 * textarea for editing.  It deliberately avoids a heavy editor dependency.
 */
export default function CodeEditor({
  id,
  value,
  onChange,
  disabled = false,
  height = 320,
  placeholder,
}: Props) {
  const gutter = useRef<HTMLDivElement>(null);
  const layer = useRef<HTMLPreElement>(null);

  const lines = useMemo(() => value.split('\n').length, [value]);
  const highlighted = useMemo(() => highlight(value), [value]);

  return (
    <div className="code-editor" style={{ height }}>
      <div className="code-editor-gutter" ref={gutter}>
        {Array.from({ length: lines }, (_, index) => (
          <div key={index}>{index + 1}</div>
        ))}
      </div>
      <div className="code-editor-body">
        <pre className="code-editor-highlight" ref={layer} aria-hidden>
          <code dangerouslySetInnerHTML={{ __html: highlighted + '\n' }} />
        </pre>
        <textarea
          id={id}
          className="code-editor-input"
          value={value}
          disabled={disabled}
          placeholder={placeholder}
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          onChange={(event) => onChange(event.target.value)}
          onScroll={(event) => {
            const target = event.currentTarget;
            if (layer.current !== null) {
              layer.current.scrollTop = target.scrollTop;
              layer.current.scrollLeft = target.scrollLeft;
            }
            if (gutter.current !== null) {
              gutter.current.scrollTop = target.scrollTop;
            }
          }}
          onKeyDown={(event) => {
            if (event.key !== 'Tab') {
              return;
            }
            event.preventDefault();
            const target = event.currentTarget;
            const start = target.selectionStart;
            const end = target.selectionEnd;
            const next = `${value.slice(0, start)}    ${value.slice(end)}`;
            onChange(next);
            requestAnimationFrame(() => {
              target.selectionStart = target.selectionEnd = start + 4;
            });
          }}
        />
      </div>
    </div>
  );
}
