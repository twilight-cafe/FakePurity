import { Steps, theme } from 'antd';
import type { StepDefinition, StepKey } from './flow';

interface Props {
  steps: StepDefinition[];
  active: StepKey;
  onSelect(step: StepKey): void;
}

/**
 * The flow rail: antd's vertical Steps is the component for "a process with a
 * current position", and `onChange` makes every finished or future step a jump
 * target.  The test ids sit on the titles so a click lands on the step item.
 */
export default function FlowChart({ steps, active, onSelect }: Props) {
  const { token } = theme.useToken();
  const current = Math.max(
    0,
    steps.findIndex((step) => step.key === active),
  );

  return (
    <nav aria-label="流程" style={{ paddingTop: 4 }}>
      <div
        style={{
          fontSize: 11,
          letterSpacing: '0.12em',
          textTransform: 'uppercase',
          color: token.colorTextTertiary,
          padding: '0 4px 8px',
        }}
      >
        流程
      </div>
      <Steps
        direction="vertical"
        size="small"
        current={current}
        onChange={(index) => {
          const step = steps[index];
          if (step !== undefined) {
            onSelect(step.key);
          }
        }}
        items={steps.map((step) => ({
          title: <span data-testid={`flow-${step.key}`}>{step.title}</span>,
          icon: step.icon,
        }))}
      />
    </nav>
  );
}
