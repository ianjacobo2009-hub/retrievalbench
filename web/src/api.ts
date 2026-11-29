// Typed access to the local API. Every view gets a value or a readable error.

export interface Estimate {
  mean: number;
  low: number;
  high: number;
  n: number;
}

export interface RunSummary {
  run_id: string;
  created_at: string;
  status: string;
  pipelines: number;
  seed: number;
  split: string;
  chunkers: number;
  retrievers: number;
}

export interface Pipeline {
  pipeline_hash: string;
  label: string;
  chunker_name: string;
  retriever_name: string;
  config: { chunker: Record<string, unknown>; retriever: Record<string, unknown> };
  stats: Record<string, number | string[] | undefined> & { warnings?: string[] };
  metrics: Record<string, Estimate>;
  by_type: Record<string, Record<string, Estimate>>;
  by_overlap: Record<string, Estimate>;
  median_first_hit_rank: number | null;
  curve: { k: number; hit: Estimate; recall: Estimate }[];
}

export interface RunDetail {
  run_id: string;
  created_at: string;
  status: string;
  config: Record<string, unknown>;
  manifest: Record<string, unknown>;
  ks: number[];
  k: number;
  metrics: string[];
  n_questions: number;
  pipelines: Pipeline[];
  warnings: string[];
}

export interface QuestionRow {
  question_id: string;
  text: string;
  type: string;
  hit: number;
  mrr: number;
  recall: number;
  rank: number | null;
}

export interface QuestionPage {
  total: number;
  offset: number;
  limit: number;
  items: QuestionRow[];
}

export interface QuestionDetail {
  question_id: string;
  text: string;
  type: string;
  origin: string;
  lexical_overlap: number | null;
  pipeline: string;
  k: number;
  scores: Record<string, number | null> | null;
  gold: { doc_id: string; source_path: string; evidence: number; before: string; span: string; after: string }[];
  retrieved: {
    rank: number;
    chunk_id: string;
    source_path: string;
    score: number;
    text: string;
    matches: number[];
  }[];
}

export interface Comparison {
  a: { ref: string; label: string; chunker_name: string; retriever_name: string };
  b: { ref: string; label: string; chunker_name: string; retriever_name: string };
  k: number;
  metric: string;
  difference: Estimate;
  share_not_better: number;
  only_a: number;
  only_b: number;
}

export interface Dataset {
  documents: number;
  characters: number;
  median_document_chars: number;
  languages: Record<string, number>;
  questions: number;
  by_type: Record<string, number>;
  by_split: Record<string, number>;
  by_origin: Record<string, number>;
  validated: number;
  multi_evidence: number;
  with_duplicate_locations: number;
  overlap_buckets: Record<string, number>;
  rejected: Record<string, number>;
  documents_list: { doc_id: string; source_path: string; language: string; characters: number }[];
}

export interface Check {
  name: string;
  status: "ok" | "warn" | "fail";
  detail: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export async function get<T>(path: string, params: Record<string, string | number | undefined> = {}): Promise<T> {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") query.set(key, String(value));
  }
  const url = query.size ? `${path}?${query}` : path;
  let response: Response;
  try {
    response = await fetch(url);
  } catch {
    throw new ApiError("RetrievalBench is not responding. If you started it from a terminal, check that it is still running.", 0);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = ((await response.json()) as { detail?: string }).detail ?? detail;
    } catch {
      // keep the status text
    }
    throw new ApiError(String(detail), response.status);
  }
  return (await response.json()) as T;
}

export interface ProjectInfo {
  open: boolean;
  demo_available: boolean;
  config_path?: string | null;
  name?: string;
  corpus?: string;
  documents?: number;
  questions?: number;
  split?: string;
  setups?: number;
  models?: { name: string; ready: boolean }[];
  runs?: number;
  complete_runs?: number;
  run: RunStatus;
}

export interface RunStatus {
  running: boolean;
  done: number;
  total: number;
  current: string;
  run_id: string | null;
  error: string | null;
  log: string[];
}

function sessionToken(): string {
  return document.querySelector<HTMLMetaElement>('meta[name="rb-token"]')?.content ?? "";
}

// Actions that change something carry the session token in a custom header; see
// server/app.py for why that keeps other websites from triggering them.
export async function post<T>(path: string, body: unknown = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-RB-Token": sessionToken() },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("RetrievalBench is not responding. Close the window and open the app again.", 0);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = ((await response.json()) as { detail?: string }).detail ?? detail;
    } catch {
      // keep the status text
    }
    throw new ApiError(String(detail), response.status);
  }
  return (await response.json()) as T;
}

interface DesktopBridge {
  pick_folder(): Promise<string | null>;
  pick_config(): Promise<string | null>;
}

// Present only inside the desktop app (pywebview); the browser version asks for a path.
export function desktop(): DesktopBridge | null {
  return (window as unknown as { pywebview?: { api?: DesktopBridge } }).pywebview?.api ?? null;
}
