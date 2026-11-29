// Shared navigation state: which run the dashboard is looking at.
import { get, type RunDetail, type RunSummary } from "./api";

let runsCache: RunSummary[] | null = null;
const detailCache = new Map<string, RunDetail>();

// Called after a project opens or a run finishes, so no screen shows old numbers.
export function forget(): void {
  runsCache = null;
  detailCache.clear();
}

export async function runs(): Promise<RunSummary[]> {
  runsCache ??= (await get<{ items: RunSummary[] }>("/api/runs")).items;
  return runsCache;
}

export async function latestRunId(): Promise<string | null> {
  const list = await runs();
  return list.find((r) => r.status === "complete")?.run_id ?? list[0]?.run_id ?? null;
}

export async function runDetail(runId: string, k?: number): Promise<RunDetail> {
  const key = `${runId}:${k ?? ""}`;
  const cached = detailCache.get(key);
  if (cached) return cached;
  const detail = await get<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`, { k });
  detailCache.set(key, detail);
  return detail;
}

export function navigate(path: string, params: Record<string, string | number | undefined> = {}): void {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") query.set(key, String(value));
  }
  location.hash = query.size ? `${path}?${query}` : path;
}

export function href(path: string, params: Record<string, string | number | undefined> = {}): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") query.set(key, String(value));
  }
  return `#${path}${query.size ? `?${query}` : ""}`;
}
