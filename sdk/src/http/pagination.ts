import { PAGE_LIMITS, type PageLimitEndpoint } from '../constants';
import { FakeDreamValidationError } from '../errors';

export interface PaginationInput {
  offset?: number;
  limit?: number;
  page?: number;
  pageSize?: number;
}

function positiveInteger(name: string, value: number, minimum: number, maximum?: number): number {
  if (!Number.isInteger(value) || value < minimum) {
    throw new FakeDreamValidationError(`${name} must be an integer >= ${minimum}`, name);
  }
  if (maximum !== undefined && value > maximum) {
    throw new FakeDreamValidationError(`${name} must be <= ${maximum}`, name);
  }
  return value;
}

export function resolvePagination(
  input: PaginationInput | undefined,
  endpoint: PageLimitEndpoint,
): Record<string, number> {
  const query: Record<string, number> = {};
  if (input === undefined) return query;
  const hasOffset = input.offset !== undefined;
  const hasLimit = input.limit !== undefined;
  const hasPage = input.page !== undefined;
  const hasPageSize = input.pageSize !== undefined;
  if ((hasOffset || hasLimit) && (hasPage || hasPageSize)) {
    throw new FakeDreamValidationError(
      'use either offset/limit or page/pageSize, not both',
      'pagination',
    );
  }
  const maxLimit = PAGE_LIMITS[endpoint].maxLimit;
  if (hasOffset) query.offset = positiveInteger('offset', input.offset as number, 0);
  if (hasLimit) query.limit = positiveInteger('limit', input.limit as number, 1, maxLimit);
  if (hasPage) query.page = positiveInteger('page', input.page as number, 1);
  if (hasPageSize) query.page_size = positiveInteger('pageSize', input.pageSize as number, 1, maxLimit);
  return query;
}
