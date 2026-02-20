"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Image from "next/image";
import { useDropzone } from "react-dropzone";
import JSZip from "jszip";

type ToolId =
  | "multi-prober"
  | "manual-prober"
  | "surrogate-model"
  | "side-gate-effect";

type UploadStatus = "waiting" | "uploading" | "analyzing" | "done" | "error" | "canceled";
type ConfigFieldType = "str" | "int" | "float" | "bool" | "list";
type ConfigField = {
  key: string;
  type: ConfigFieldType;
  default: string | number | boolean | string[] | number[];
};
type Subtool = { id: string; label: string };
type AnalysisInfo = { analysis_id: ToolId; subtools: Subtool[] };
type WritableFileStream = {
  write(data: BufferSource): Promise<void>;
  close(): Promise<void>;
};
type AppFileHandle = {
  createWritable(): Promise<WritableFileStream>;
};
type AppDirectoryHandle = {
  name?: string;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<AppFileHandle>;
};

type UploadItem = {
  id: string;
  file: File;
  progress: number;
  status: UploadStatus;
  message?: string;
};
type RunResult = {
  id: string;
  uploadId: string;
  uploadName: string;
  toolId: ToolId;
  subtoolId: string;
  images: { filename: string; data: string }[];
  configSnapshot: Record<string, unknown>;
};
type FormatModal = { open: boolean; message: string };
type SurrogateArtifact = {
  artifact_id: string;
  name: string;
  kind: "model" | "image" | "binary";
  content_type: string;
  download_url: string;
};
type SurrogateJob = {
  job_id: string;
  uploadId: string;
  uploadName: string;
  subtoolId: string;
  phase: "train" | "test";
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  progress: number;
  epoch?: number | null;
  total_epoch?: number | null;
  metrics?: Record<string, number | null | undefined>;
  error?: string | null;
  artifacts: SurrogateArtifact[];
};

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";
const TOOL_LABEL: Record<ToolId, string> = {
  "multi-prober": "マルチプローバー",
  "manual-prober": "Keythrey",
  "side-gate-effect": "サイドゲート効果",
  "surrogate-model": "サロゲートモデル",
};

const FALLBACK_ANALYSES: AnalysisInfo[] = [
  { analysis_id: "multi-prober", subtools: [{ id: "iv", label: "IV" }, { id: "ti", label: "TI" }, { id: "tv", label: "TV" }] },
  { analysis_id: "manual-prober", subtools: [{ id: "iv", label: "IV" }, { id: "ti", label: "TI" }, { id: "tv", label: "TV" }] },
  { analysis_id: "side-gate-effect", subtools: [{ id: "dc", label: "DC" }] },
  { analysis_id: "surrogate-model", subtools: [{ id: "mlp", label: "MLP" }, { id: "transformer", label: "Transformer" }] },
];

const FALLBACK_CONFIG: Record<string, ConfigField[]> = {
  "multi-prober:iv": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E1"] },
    { key: "output_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
  ],
  "multi-prober:ti": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "output_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
  ],
  "multi-prober:tv": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E1"] },
  ],
  "manual-prober:iv": [
    { key: "columns", type: "list", default: ["Time", "V_in", "V_out"] },
    { key: "input_column", type: "str", default: "V_in" },
    { key: "output_column", type: "str", default: "V_out" },
  ],
  "manual-prober:ti": [
    { key: "columns", type: "list", default: ["Time", "V_in", "V_out"] },
    { key: "output_column", type: "str", default: "V_out" },
  ],
  "manual-prober:tv": [
    { key: "columns", type: "list", default: ["Time", "V_in", "V_out"] },
    { key: "input_column", type: "str", default: "V_in" },
  ],
  "side-gate-effect:dc": [
    { key: "block_size", type: "int", default: 5000 },
    { key: "discard_edge", type: "int", default: 500 },
    { key: "min_block_length", type: "int", default: 4750 },
    { key: "input1_col", type: "str", default: "E3" },
    { key: "input2_col", type: "str", default: "E5" },
    { key: "output_col", type: "str", default: "E4" },
    { key: "dc_axis", type: "str", default: "input2" },
    { key: "discard_n", type: "int", default: 0 },
  ],
  "surrogate-model:mlp": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
    { key: "output_columns", type: "list", default: ["E1"] },
    { key: "discard_points", type: "int", default: 20000 },
    { key: "train_size", type: "float", default: 0.8 },
    { key: "valid_size", type: "float", default: 0.1 },
    { key: "test_size", type: "float", default: 0.1 },
    { key: "dims", type: "list", default: [90, 90, 90, 90, 90] },
    { key: "dropout", type: "float", default: 0.3 },
    { key: "batch_size", type: "int", default: 64 },
    { key: "AF", type: "str", default: "Sigmoid" },
    { key: "lr", type: "float", default: 0.001 },
    { key: "weight_decay", type: "float", default: 0.0 },
    { key: "num_epochs", type: "int", default: 100 },
    { key: "patience", type: "int", default: 5 },
    { key: "min_delta", type: "float", default: 0.0001 },
  ],
  "surrogate-model:transformer": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
    { key: "output_columns", type: "list", default: ["E1"] },
    { key: "discard_points", type: "int", default: 20000 },
    { key: "train_size", type: "float", default: 0.8 },
    { key: "valid_size", type: "float", default: 0.1 },
    { key: "test_size", type: "float", default: 0.1 },
    { key: "batch_size", type: "int", default: 64 },
    { key: "lr", type: "float", default: 0.001 },
    { key: "weight_decay", type: "float", default: 0.0 },
    { key: "epochs", type: "int", default: 100 },
    { key: "patience", type: "int", default: 5 },
    { key: "min_delta", type: "float", default: 0.0001 },
    { key: "d_model", type: "int", default: 64 },
    { key: "n_encoder", type: "int", default: 3 },
    { key: "n_heads", type: "int", default: 4 },
    { key: "dropout", type: "float", default: 0.1 },
    { key: "sl", type: "int", default: 50 },
    { key: "fl", type: "int", default: 1 },
  ],
  "surrogate-model-test:mlp": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
    { key: "output_columns", type: "list", default: ["E1"] },
    { key: "discard_points", type: "int", default: 20000 },
    { key: "dims", type: "list", default: [90, 90, 90, 90, 90] },
    { key: "dropout", type: "float", default: 0.3 },
    { key: "batch_size", type: "int", default: 64 },
    { key: "AF", type: "str", default: "Sigmoid" },
  ],
  "surrogate-model-test:transformer": [
    { key: "columns", type: "list", default: ["time", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"] },
    { key: "input_columns", type: "list", default: ["E4", "E5", "E7", "E9", "E11", "E13", "E15"] },
    { key: "output_columns", type: "list", default: ["E1"] },
    { key: "discard_points", type: "int", default: 20000 },
    { key: "batch_size", type: "int", default: 64 },
    { key: "d_model", type: "int", default: 64 },
    { key: "n_encoder", type: "int", default: 3 },
    { key: "n_heads", type: "int", default: 4 },
    { key: "dropout", type: "float", default: 0.1 },
    { key: "sl", type: "int", default: 50 },
    { key: "fl", type: "int", default: 1 },
  ],
};
const EMPTY_CONFIG: Record<string, unknown> = {};

const keyOf = (toolId: ToolId, subtoolId: string) => `${toolId}:${subtoolId}`;
const keyOfSurrogateTest = (subtoolId: string) => `surrogate-model-test:${subtoolId}`;

const extractColumnsFromHeaderLine = (line: string): string[] => {
  const raw = line.split(",").map((v) => v.trim());
  const columns: string[] = [];
  for (const cell of raw) {
    if (cell === "") break;
    columns.push(cell);
  }
  return columns;
};

const normalizeAutoColumns = (toolId: ToolId, columns: string[]): string[] => {
  if (toolId === "manual-prober") return columns;
  if (columns.length < 2) return columns;

  const first = columns[0].toLowerCase();
  const rest = columns.slice(1);
  const allV = rest.length > 0 && rest.every((col) => col.toLowerCase() === "v");
  if (first === "sec" && allV) {
    return ["time", ...rest.map((_col, index) => `E${index + 1}`)];
  }
  return columns;
};

const ensureColumnsField = (fields: ConfigField[]): ConfigField[] => {
  if (fields.some((f) => f.key === "columns")) return fields;
  return [{ key: "columns", type: "list", default: [] }, ...fields];
};

const normalizeInitialConfig = (config: Record<string, unknown>): Record<string, unknown> => {
  const next = { ...config };
  if ("input_columns" in next) next.input_columns = [];
  if ("output_columns" in next) next.output_columns = [];
  if ("input_column" in next) next.input_column = "";
  if ("output_column" in next) next.output_column = "";
  return next;
};

const COMMON_LABELS: Record<string, string> = {
  columns: "CSV列名一覧",
  input_columns: "入力列",
  output_columns: "出力列",
  input_column: "入力列",
  output_column: "出力列",
  block_size: "各DC組み合わせごとで使用するデータ点数",
  discard_edge: "各DC組み合わせごとの端点除外数",
  min_block_length: "最小ブロック長",
  input1_col: "入力1列名",
  input2_col: "入力2列名",
  output_col: "出力列名",
  dc_axis: "固定軸",
  discard_n: "先頭破棄行数",
  discard_points: "先頭除外データ数",
  sl: "系列長 (SL)",
  fl: "予測長 (FL)",
  train_size: "学習データ比率",
  valid_size: "検証データ比率",
  test_size: "テストデータ比率",
  dims: "隠れ層ユニット数リスト",
  AF: "活性化関数",
  lr: "学習率",
  weight_decay: "重み減衰",
  num_epochs: "エポック数",
  epochs: "エポック数",
  patience: "早期終了 patience",
  min_delta: "早期終了 min_delta",
  batch_size: "バッチサイズ",
  d_model: "埋め込み次元",
  n_encoder: "Encoder層数",
  n_heads: "Attentionヘッド数",
};

function settingLabel(toolId: ToolId, _subtoolId: string, key: string): string {
  if (toolId === "manual-prober" && key === "columns") return "CSV列名一覧 (Time, V_in, V_out)";
  if (toolId === "multi-prober" && key === "columns") return "CSV列名一覧 (time, E1..E16)";
  if (toolId === "surrogate-model" && key === "input_columns") return "入力候補列";
  if (toolId === "surrogate-model" && key === "output_columns") return "出力候補列";
  return COMMON_LABELS[key] ?? key;
}

const COMMON_DESCRIPTIONS: Record<string, string> = {
  columns: "CSV整形時に期待する列ヘッダーです。前処理で列名チェックや列再設定に使われます。",
  input_columns: "解析で入力として使う列一覧です。IV/TVやサロゲート描画の入力系列に利用されます。",
  output_columns: "解析で出力として使う列一覧です。IV/TIやサロゲート描画の出力系列に利用されます。",
  input_column: "単一入力列として読み込まれ、ManualProberの解析で使われます。",
  output_column: "単一出力列として読み込まれ、ManualProberの解析で使われます。",
  block_size: "SideGateEffectで1ブロックとして平均化するデータ点数です。",
  discard_edge: "各ブロックの先頭・末尾から除外する点数です。",
  min_block_length: "この長さ未満のブロックを無視するための閾値です。",
  input1_col: "SideGateEffectで入力1として読む列名です。",
  input2_col: "SideGateEffectで入力2として読む列名です。",
  output_col: "SideGateEffectで平均化・比較する出力列名です。",
  dc_axis: "SideGateEffectで固定する軸（input1 or input2）を指定します。",
  discard_n: "整形済みCSVの先頭から追加で破棄する行数です。",
  discard_points: "SurrogateModelで先頭から除外するデータ数です。",
  sl: "SurrogateModelの入力系列長（Sequence Length）です。",
  fl: "SurrogateModelの予測長（Future Length）です。",
  train_size: "学習データに割り当てる比率です。",
  valid_size: "検証データに割り当てる比率です。",
  test_size: "テストデータに割り当てる比率です。",
  dims: "MLPの各隠れ層のユニット数です（例: [90,90,90]）。",
  AF: "MLPで使う活性化関数名です。",
  lr: "最適化の学習率です。",
  weight_decay: "L2正則化係数です。",
  num_epochs: "MLP学習エポック数です。",
  epochs: "Transformer学習エポック数です。",
  patience: "検証損失が改善しない場合の早期終了待機エポックです。",
  min_delta: "改善とみなす最小損失差分です。",
  batch_size: "1回の更新で使うサンプル数です。",
  d_model: "Transformer埋め込み次元です。",
  n_encoder: "Transformer Encoder層数です。",
  n_heads: "Transformer Multi-Head Attentionのヘッド数です。",
};

function settingDescription(toolId: ToolId, subtoolId: string, key: string): string {
  if (toolId === "multi-prober" && subtoolId === "iv" && (key === "input_columns" || key === "output_columns")) {
    return "MultiProberのIV処理で、入出力列の全組み合わせをループしてPNGを生成する対象列です。";
  }
  if (toolId === "manual-prober" && subtoolId === "iv" && (key === "input_column" || key === "output_column")) {
    return "ManualProberのIV処理で、1組の入出力列として読み込まれ描画に使われます。";
  }
  return COMMON_DESCRIPTIONS[key] ?? "この設定値は内部の解析処理で参照されます。";
}

function uploadAndAnalyze(
  toolId: ToolId,
  subtoolId: string,
  file: File,
  config: Record<string, unknown>,
  onProgress: (value: number) => void,
  onXhrStateChange?: (xhr: XMLHttpRequest, state: "open" | "close") => void,
): Promise<{ images: { filename: string; data: string }[] }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    onXhrStateChange?.(xhr, "open");
    const close = () => onXhrStateChange?.(xhr, "close");
    xhr.open("POST", `${API_BASE_URL}/analyze/${toolId}/${subtoolId}?output_mode=base64`);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      onProgress(Math.min(95, Math.round((event.loaded / event.total) * 95)));
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        close();
        resolve(xhr.response as { images: { filename: string; data: string }[] });
        return;
      }
      const detail = xhr.response?.detail;
      close();
      if (detail?.fix_instructions?.length) return reject(new Error(detail.fix_instructions.join(" / ")));
      reject(new Error(typeof detail === "string" ? detail : "解析に失敗しました。"));
    };
    xhr.onerror = () => {
      close();
      reject(new Error("通信エラーが発生しました。"));
    };
    xhr.onabort = () => {
      close();
      reject(new Error("解析を中断しました。"));
    };
    const formData = new FormData();
    formData.append("file", file);
    formData.append("config", JSON.stringify(config));
    xhr.send(formData);
  });
}

async function createSurrogateJob(
  subtoolId: string,
  file: File,
  config: Record<string, unknown>,
): Promise<{ job_id: string }> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("config", JSON.stringify(config));
  const res = await fetch(`${API_BASE_URL}/jobs/surrogate-model/${subtoolId}`, {
    method: "POST",
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) {
    const detail = data?.detail;
    if (detail?.fix_instructions?.length) throw new Error(detail.fix_instructions.join(" / "));
    throw new Error(typeof detail === "string" ? detail : "ジョブ開始に失敗しました。");
  }
  return data as { job_id: string };
}

async function createSurrogateTestJob(
  subtoolId: string,
  file: File,
  modelFile: File,
  config: Record<string, unknown>,
): Promise<{ job_id: string }> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_file", modelFile);
  formData.append("config", JSON.stringify(config));
  const res = await fetch(`${API_BASE_URL}/jobs/surrogate-model/test/${subtoolId}`, {
    method: "POST",
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) {
    const detail = data?.detail;
    if (detail?.fix_instructions?.length) throw new Error(detail.fix_instructions.join(" / "));
    throw new Error(typeof detail === "string" ? detail : "テストジョブ開始に失敗しました。");
  }
  return data as { job_id: string };
}

async function fetchJobArtifact(path: string, fallbackName: string): Promise<{ bytes: Uint8Array; filename: string; contentType: string }> {
  const res = await fetch(`${API_BASE_URL}${path}`);
  if (!res.ok) {
    throw new Error("成果物の取得に失敗しました。");
  }
  const buffer = await res.arrayBuffer();
  const disposition = res.headers.get("content-disposition") ?? "";
  const match = disposition.match(/filename=\"?([^\";]+)\"?/i);
  const parsedName = match?.[1]?.trim();
  return {
    bytes: new Uint8Array(buffer),
    filename: parsedName && parsedName.length > 0 ? parsedName : fallbackName,
    contentType: res.headers.get("content-type") ?? "application/octet-stream",
  };
}

export default function Home() {
  const [analyses, setAnalyses] = useState<AnalysisInfo[]>(FALLBACK_ANALYSES);
  const [activeTool, setActiveTool] = useState<ToolId>("multi-prober");
  const [activeSubtoolByTool, setActiveSubtoolByTool] = useState<Partial<Record<ToolId, string>>>({
    "multi-prober": "iv",
    "manual-prober": "iv",
    "side-gate-effect": "dc",
    "surrogate-model": "mlp",
  });
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [selectedUploadIds, setSelectedUploadIds] = useState<string[]>([]);
  const [runResults, setRunResults] = useState<RunResult[]>([]);
  const [surrogateJobs, setSurrogateJobs] = useState<SurrogateJob[]>([]);
  const [surrogateMode, setSurrogateMode] = useState<"train" | "test">("train");
  const [surrogateModelFile, setSurrogateModelFile] = useState<File | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [theoryOpen, setTheoryOpen] = useState(false);
  const [theoryTab, setTheoryTab] = useState<"mlp" | "transformer">("mlp");
  const [infoModal, setInfoModal] = useState<{ title: string; description: string } | null>(null);
  const [downloadNotice, setDownloadNotice] = useState<{ title: string; message: string } | null>(null);
  const [formatModal, setFormatModal] = useState<FormatModal>({ open: false, message: "" });
  const [errorText, setErrorText] = useState<string | null>(null);
  const [downloadDirHandle, setDownloadDirHandle] = useState<AppDirectoryHandle | null>(null);
  const [downloadDirName, setDownloadDirName] = useState<string>("未選択");
  const [configFieldsByKey, setConfigFieldsByKey] = useState<Record<string, ConfigField[]>>({});
  const [configValuesByKey, setConfigValuesByKey] = useState<Record<string, Record<string, unknown>>>({});
  const [autoColumnsByTool, setAutoColumnsByTool] = useState<Partial<Record<ToolId, string[]>>>({});
  const [fixedColumnsByKey, setFixedColumnsByKey] = useState<Record<string, boolean>>({});
  const activeToolRef = useRef<ToolId>(activeTool);
  const surrogateModeRef = useRef<"train" | "test">(surrogateMode);
  const activeXhrsRef = useRef<Set<XMLHttpRequest>>(new Set());
  const activeSurrogateJobIdsRef = useRef<Set<string>>(new Set());
  const cancelRequestedRef = useRef(false);

  const activeSubtool =
    activeSubtoolByTool[activeTool] ??
    analyses.find((a) => a.analysis_id === activeTool)?.subtools[0]?.id ??
    "";
  const activeKey = activeTool === "surrogate-model" && surrogateMode === "test"
    ? keyOfSurrogateTest(activeSubtool)
    : keyOf(activeTool, activeSubtool);
  const activeFields = useMemo(
    () => configFieldsByKey[activeKey] ?? [],
    [configFieldsByKey, activeKey],
  );
  const columnsField = useMemo(() => {
    return activeFields.find((field) => field.key === "columns") ?? null;
  }, [activeFields]);
  const nonColumnsFields = useMemo(() => {
    return activeFields.filter((field) => field.key !== "columns");
  }, [activeFields]);
  const activeConfig = useMemo(
    () => configValuesByKey[activeKey] ?? EMPTY_CONFIG,
    [configValuesByKey, activeKey],
  );

  useEffect(() => {
    activeToolRef.current = activeTool;
  }, [activeTool]);

  useEffect(() => {
    surrogateModeRef.current = surrogateMode;
  }, [surrogateMode]);

  useEffect(() => {
    const loadAnalyses = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/analyses`);
        if (!res.ok) throw new Error();
        const data = (await res.json()) as { analyses: AnalysisInfo[] };
        if (data.analyses?.length) setAnalyses(data.analyses);
      } catch {
        setErrorText("API接続に失敗したため、ローカル定義の解析ツールを使用しています。");
      }
    };
    void loadAnalyses();
  }, []);

  useEffect(() => {
    const loadConfigs = async () => {
      for (const analysis of analyses) {
        for (const sub of analysis.subtools) {
          const k = keyOf(analysis.analysis_id, sub.id);
          if (!configFieldsByKey[k]) {
            try {
              const res = await fetch(`${API_BASE_URL}/config/${analysis.analysis_id}/${sub.id}`);
              if (!res.ok) throw new Error();
              const data = (await res.json()) as { fields: ConfigField[] };
              const fields = ensureColumnsField(data.fields ?? []);
              setConfigFieldsByKey((prev) => ({ ...prev, [k]: fields }));
              setConfigValuesByKey((prev) => {
                if (prev[k]) return prev;
                return {
                  ...prev,
                  [k]: normalizeInitialConfig(
                    Object.fromEntries(fields.map((f) => [f.key, f.default])),
                  ),
                };
              });
            } catch {
              const fallback = ensureColumnsField(FALLBACK_CONFIG[k] ?? []);
              setConfigFieldsByKey((prev) => ({ ...prev, [k]: fallback }));
              setConfigValuesByKey((prev) => {
                if (prev[k]) return prev;
                return {
                  ...prev,
                  [k]: normalizeInitialConfig(
                    Object.fromEntries(fallback.map((f) => [f.key, f.default])),
                  ),
                };
              });
            }
          }

          if (analysis.analysis_id === "surrogate-model") {
            const tk = keyOfSurrogateTest(sub.id);
            if (!configFieldsByKey[tk]) {
              try {
                const res = await fetch(`${API_BASE_URL}/config/surrogate-model-test/${sub.id}`);
                if (!res.ok) throw new Error();
                const data = (await res.json()) as { fields: ConfigField[] };
                const fields = ensureColumnsField(data.fields ?? []);
                setConfigFieldsByKey((prev) => ({ ...prev, [tk]: fields }));
                setConfigValuesByKey((prev) => {
                  if (prev[tk]) return prev;
                  return {
                    ...prev,
                    [tk]: normalizeInitialConfig(
                      Object.fromEntries(fields.map((f) => [f.key, f.default])),
                    ),
                  };
                });
              } catch {
                const fallback = ensureColumnsField(FALLBACK_CONFIG[tk] ?? []);
                setConfigFieldsByKey((prev) => ({ ...prev, [tk]: fallback }));
                setConfigValuesByKey((prev) => {
                  if (prev[tk]) return prev;
                  return {
                    ...prev,
                    [tk]: normalizeInitialConfig(
                      Object.fromEntries(fallback.map((f) => [f.key, f.default])),
                    ),
                  };
                });
              }
            }
          }
        }
      }
    };
    void loadConfigs();
  }, [analyses, configFieldsByKey]);

  const validateAndExtractColumns = useCallback(
    async (file: File, toolId: ToolId): Promise<{ ok: boolean; columns: string[] }> => {
      const text = await file.text();
      const lines = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
      const headerIndex =
        toolId === "manual-prober" ? 1 : toolId === "side-gate-effect" ? 0 : 10;
      const line = lines[headerIndex] ?? "";
      const columns = extractColumnsFromHeaderLine(line);
      if (!line || columns.length < 2) {
        return { ok: false, columns: [] };
      }
      return { ok: true, columns };
    },
    [],
  );

  const isSurrogateTestMode = activeTool === "surrogate-model" && surrogateMode === "test";
  const { getRootProps: getCsvRootProps, getInputProps: getCsvInputProps, isDragActive: isCsvDragActive } = useDropzone({
    accept: { "text/csv": [".csv"] },
    multiple: true,
    onDrop: async (accepted) => {
      const currentTool = activeToolRef.current;
      const currentSurrogateMode = surrogateModeRef.current;
      const files = accepted.filter((f) => f.name.toLowerCase().endsWith(".csv"));
      const validEntries: UploadItem[] = [];
      for (const file of files) {
        const result = await validateAndExtractColumns(file, currentTool);
        if (!result.ok) {
          setFormatModal({
            open: true,
            message: "マシンからダウンロードしてきたフォーマットのままアップロードしてください。",
          });
          continue;
        }
        const normalizedColumns = normalizeAutoColumns(currentTool, result.columns);
        setAutoColumnsByTool((prev) => ({ ...prev, [currentTool]: normalizedColumns }));
        const subtools = analyses.find((a) => a.analysis_id === currentTool)?.subtools ?? [];
        setConfigValuesByKey((prev) => {
          const next = { ...prev };
          for (const sub of subtools) {
            const k = keyOf(currentTool, sub.id);
            if (fixedColumnsByKey[k]) {
              continue;
            }
            const current = next[k] ?? {};
            next[k] = { ...current, columns: normalizedColumns };
            if (currentTool === "surrogate-model" && currentSurrogateMode === "test") {
              const tk = keyOfSurrogateTest(sub.id);
              if (!fixedColumnsByKey[tk]) {
                const currentTest = next[tk] ?? {};
                next[tk] = { ...currentTest, columns: normalizedColumns };
              }
            }
          }
          return next;
        });
        validEntries.push({
          id: `${file.name}-${file.size}-${Date.now()}-${Math.random()}`,
          file,
          progress: 0,
          status: "waiting",
        });
      }
      if (validEntries.length > 0) {
        setUploads((prev) => [...prev, ...validEntries]);
        setSelectedUploadIds((prev) => [...prev, ...validEntries.map((e) => e.id)]);
      }
    },
  });
  const { getRootProps: getPtRootProps, getInputProps: getPtInputProps, isDragActive: isPtDragActive } = useDropzone({
    accept: { "application/octet-stream": [".pt"] },
    multiple: false,
    onDrop: (accepted) => {
      const pt = accepted.find((f) => f.name.toLowerCase().endsWith(".pt"));
      if (!pt) {
        setFormatModal({ open: true, message: "モデルファイル（.pt）をアップロードしてください。" });
        return;
      }
      setSurrogateModelFile(pt);
    },
  });

  const updateSurrogateJob = useCallback((jobId: string, patch: Partial<SurrogateJob>) => {
    setSurrogateJobs((prev) => prev.map((job) => (job.job_id === jobId ? { ...job, ...patch } : job)));
  }, []);

  const cancelAnalysis = useCallback(async () => {
    cancelRequestedRef.current = true;
    activeXhrsRef.current.forEach((xhr) => {
      try {
        xhr.abort();
      } catch {
        // ignore
      }
    });
    activeXhrsRef.current.clear();

    const jobIds = Array.from(activeSurrogateJobIdsRef.current);
    await Promise.all(
      jobIds.map((jobId) =>
        fetch(`${API_BASE_URL}/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => null),
      ),
    );
    setUploads((prev) =>
      prev.map((u) =>
        u.status === "uploading" || u.status === "analyzing"
          ? { ...u, status: "canceled", message: "解析を中断しました。" }
          : u,
      ),
    );
    setIsRunning(false);
  }, []);

  const startAnalysis = useCallback(async () => {
    cancelRequestedRef.current = false;
    if (!activeSubtool) return;
    const isSurrogateTest = activeTool === "surrogate-model" && surrogateMode === "test";
    const targets = uploads.filter((u) => selectedUploadIds.includes(u.id));
    if (!targets.length) return;

    const hasInputColumns = activeFields.some((f) => f.key === "input_columns");
    const hasOutputColumns = activeFields.some((f) => f.key === "output_columns");
    const hasInputColumn = activeFields.some((f) => f.key === "input_column");
    const hasOutputColumn = activeFields.some((f) => f.key === "output_column");

    const inputColumns = Array.isArray(activeConfig.input_columns)
      ? activeConfig.input_columns.filter((v) => String(v).trim() !== "")
      : [];
    const outputColumns = Array.isArray(activeConfig.output_columns)
      ? activeConfig.output_columns.filter((v) => String(v).trim() !== "")
      : [];
    const inputColumn = String(activeConfig.input_column ?? "").trim();
    const outputColumn = String(activeConfig.output_column ?? "").trim();

    const inputNotSelected =
      (hasInputColumns && inputColumns.length === 0) ||
      (hasInputColumn && inputColumn.length === 0);
    const outputNotSelected =
      (hasOutputColumns && outputColumns.length === 0) ||
      (hasOutputColumn && outputColumn.length === 0);

    if (inputNotSelected || outputNotSelected) {
      setFormatModal({
        open: true,
        message: "設定の入力列 または 出力列のチェックが全て外れています。",
      });
      return;
    }

    for (const item of targets) {
      const check = await validateAndExtractColumns(item.file, activeTool);
      if (!check.ok) {
        setFormatModal({
          open: true,
          message: "マシンからダウンロードしてきたフォーマットのままアップロードしてください。",
        });
        return;
      }
    }

    setIsRunning(true);
    if (activeTool === "surrogate-model") {
      if (isSurrogateTest && !surrogateModelFile) {
        setFormatModal({
          open: true,
          message: "テスト実行にはモデルファイル（.pt）のアップロードが必要です。",
        });
        setIsRunning(false);
        return;
      }

      await Promise.all(
        targets.map(async (item) => {
          setUploads((prev) =>
            prev.map((u) => (u.id === item.id ? { ...u, status: "analyzing", progress: 1 } : u)),
          );
          try {
            const { job_id } =
              surrogateMode === "train"
                ? await createSurrogateJob(activeSubtool, item.file, activeConfig)
                : await createSurrogateTestJob(activeSubtool, item.file, surrogateModelFile as File, activeConfig);
            activeSurrogateJobIdsRef.current.add(job_id);
            setSurrogateJobs((prev) => [
              ...prev,
              {
                job_id,
                uploadId: item.id,
                uploadName: item.file.name,
                subtoolId: activeSubtool,
                phase: surrogateMode,
                status: "queued",
                progress: 0,
                artifacts: [],
              },
            ]);

            await new Promise<void>((resolve, reject) => {
              const es = new EventSource(`${API_BASE_URL}/jobs/${job_id}/events`);
              es.onmessage = (event) => {
                const payload = JSON.parse(event.data) as {
                  type: string;
                  job: {
                    status: SurrogateJob["status"];
                    progress: number;
                    epoch?: number | null;
                    total_epoch?: number | null;
                    metrics?: Record<string, number | null | undefined>;
                    error?: string | null;
                    artifacts?: SurrogateArtifact[];
                  };
                };
                const job = payload.job;
                updateSurrogateJob(job_id, {
                  status: job.status,
                  progress: job.progress ?? 0,
                  epoch: job.epoch,
                  total_epoch: job.total_epoch,
                  metrics: job.metrics,
                  error: job.error,
                  artifacts: job.artifacts ?? [],
                });
                setUploads((prev) =>
                  prev.map((u) =>
                    u.id === item.id
                      ? {
                          ...u,
                          progress: job.progress ?? 0,
                          status: job.status === "failed" ? "error" : job.status === "succeeded" ? "done" : "analyzing",
                          message: job.error ?? undefined,
                        }
                      : u,
                  ),
                );
                if (job.status === "succeeded") {
                  activeSurrogateJobIdsRef.current.delete(job_id);
                  es.close();
                  resolve();
                } else if (job.status === "failed" || job.status === "canceled") {
                  activeSurrogateJobIdsRef.current.delete(job_id);
                  es.close();
                  reject(new Error(job.error ?? `${surrogateMode === "train" ? "学習" : "テスト"}ジョブが失敗しました。`));
                }
              };
              es.onerror = () => {
                activeSurrogateJobIdsRef.current.delete(job_id);
                es.close();
                reject(new Error("進捗ストリームの接続に失敗しました。"));
              };
            });
          } catch (error) {
            const message = error instanceof Error ? error.message : "不明なエラー";
            setUploads((prev) => prev.map((u) => (u.id === item.id ? { ...u, status: "error", progress: 100, message } : u)));
          }
        }),
      );
      setIsRunning(false);
      return;
    }

    await Promise.all(
      targets.map(async (item) => {
        setUploads((prev) =>
          prev.map((u) => (u.id === item.id ? { ...u, status: "uploading", progress: 1 } : u)),
        );
        try {
          const res = await uploadAndAnalyze(activeTool, activeSubtool, item.file, activeConfig, (value) => {
            setUploads((prev) =>
              prev.map((u) =>
                u.id === item.id ? { ...u, progress: value, status: value < 95 ? "uploading" : "analyzing" } : u,
              ),
            );
          }, (xhr, state) => {
            if (state === "open") activeXhrsRef.current.add(xhr);
            if (state === "close") activeXhrsRef.current.delete(xhr);
          });
          setUploads((prev) => prev.map((u) => (u.id === item.id ? { ...u, status: "done", progress: 100 } : u)));
          setRunResults((prev) => [
            ...prev,
            {
              id: `${item.id}-${activeTool}-${activeSubtool}-${Date.now()}`,
              uploadId: item.id,
              uploadName: item.file.name,
              toolId: activeTool,
              subtoolId: activeSubtool,
              images: res.images ?? [],
              configSnapshot: activeConfig,
            },
          ]);
        } catch (error) {
          const message = error instanceof Error ? error.message : "不明なエラー";
          setUploads((prev) => prev.map((u) => (u.id === item.id ? { ...u, status: message === "解析を中断しました。" ? "canceled" : "error", progress: 100, message } : u)));
        }
      }),
    );
    setIsRunning(false);
  }, [uploads, selectedUploadIds, activeSubtool, activeTool, activeConfig, activeFields, validateAndExtractColumns, updateSurrogateJob, surrogateMode, surrogateModelFile]);

  const overallProgress = useMemo(() => {
    if (!uploads.length) return 0;
    return Math.round(uploads.reduce((s, u) => s + u.progress, 0) / uploads.length);
  }, [uploads]);

  const allImages = useMemo(
    () =>
      runResults
        .filter((r) => r.toolId === activeTool && r.subtoolId === activeSubtool)
        .flatMap((r) =>
          r.images.map((img) => ({
            ...img,
            uploadName: r.uploadName,
            uploadId: r.uploadId,
            configSnapshot: r.configSnapshot,
          })),
        ),
    [runResults, activeTool, activeSubtool],
  );
  const activeSurrogateJobs = useMemo(
    () =>
      surrogateJobs.filter(
        (job) => job.subtoolId === activeSubtool && job.phase === surrogateMode,
      ),
    [surrogateJobs, activeSubtool, surrogateMode],
  );

  const setConfigValue = (key: string, value: unknown) => {
    setConfigValuesByKey((prev) => ({ ...prev, [activeKey]: { ...(prev[activeKey] ?? {}), [key]: value } }));
  };

  const sanitizeFilePart = (input: string) =>
    input
      .replace(/[\\/:*?"<>|]/g, "-")
      .replace(/\s+/g, "_")
      .replace(/_+/g, "_")
      .replace(/^-+|-+$/g, "")
      .slice(0, 80);

  const toSlugValue = (value: unknown): string => {
    if (Array.isArray(value)) {
      return sanitizeFilePart(
        value
          .slice(0, 4)
          .map((v) => String(v))
          .join("+"),
      );
    }
    if (typeof value === "boolean") return value ? "true" : "false";
    return sanitizeFilePart(String(value));
  };

  const buildConfigSlug = (config: Record<string, unknown>): string => {
    const entries = Object.entries(config).filter(
      ([, value]) => value !== undefined && value !== null && value !== "",
    );
    if (entries.length === 0) return "default";
    const parts = entries
      .sort(([a], [b]) => a.localeCompare(b))
      .slice(0, 4)
      .map(([key, value]) => `${sanitizeFilePart(key)}-${toSlugValue(value)}`);
    if (entries.length > 4) parts.push(`etc${entries.length - 4}`);
    return sanitizeFilePart(parts.join("__"));
  };

  const buildDownloadFilename = (
    uploadName: string,
    imageFilename: string,
    config: Record<string, unknown>,
  ) => {
    const uploadStem = sanitizeFilePart(uploadName.replace(/\.csv$/i, ""));
    const imageStem = sanitizeFilePart(imageFilename.replace(/\.png$/i, ""));
    const toolStem = sanitizeFilePart(`${activeTool}_${activeSubtool}`);
    const configStem = buildConfigSlug(config);
    return `${uploadStem}__${toolStem}__${imageStem}__${configStem}.png`;
  };

  const base64ToUint8Array = (base64: string) => {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return bytes;
  };

  const selectDownloadFolder = async () => {
    try {
      const picker = (
        window as Window & {
          showDirectoryPicker?: () => Promise<AppDirectoryHandle>;
        }
      ).showDirectoryPicker;
      if (!picker) {
        setErrorText("このブラウザは保存先フォルダ指定に未対応です。通常ダウンロードを使用します。");
        return;
      }
      const handle = await picker();
      setDownloadDirHandle(handle);
      setDownloadDirName(handle?.name ?? "選択済み");
    } catch {
      // user cancelled
    }
  };

  const saveToSelectedFolder = async (filename: string, bytes: Uint8Array) => {
    if (!downloadDirHandle) return false;
    try {
      const safeName = filename;
      const fileHandle = await downloadDirHandle.getFileHandle(safeName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes);
      await writable.close();
      return true;
    } catch {
      setErrorText("選択フォルダへの保存に失敗したため、通常ダウンロードに切り替えます。");
      return false;
    }
  };

  const downloadBase64Png = async (
    uploadName: string,
    filename: string,
    data: string,
    configSnapshot: Record<string, unknown>,
  ) => {
    const downloadName = buildDownloadFilename(uploadName, filename, configSnapshot);
    const pngBytes = base64ToUint8Array(data);
    if (await saveToSelectedFolder(downloadName, pngBytes)) {
      setDownloadNotice({
        title: "保存完了",
        message: `${downloadName} を選択フォルダに保存しました。`,
      });
      return;
    }
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${data}`;
    link.download = downloadName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setDownloadNotice({
      title: "ダウンロード完了",
      message: `${downloadName} のダウンロードを開始しました。`,
    });
  };

  const downloadAllAsZip = async () => {
    if (allImages.length === 0) return;
    const zip = new JSZip();
    for (const image of allImages) {
      const normalizedName = buildDownloadFilename(
        image.uploadName,
        image.filename,
        image.configSnapshot,
      );
      const fileName = `${sanitizeFilePart(image.uploadName.replace(/\.csv$/i, ""))}/${normalizedName}`;
      zip.file(fileName, image.data, { base64: true });
    }
    const blob = await zip.generateAsync({ type: "blob" });
    const zipName = `analysis-results__${sanitizeFilePart(`${activeTool}_${activeSubtool}`)}__${buildConfigSlug(activeConfig)}.zip`;
    if (downloadDirHandle) {
      const bytes = new Uint8Array(await blob.arrayBuffer());
      if (await saveToSelectedFolder(zipName, bytes)) {
        setDownloadNotice({
          title: "保存完了",
          message: `${zipName} を選択フォルダに保存しました。`,
        });
        return;
      }
    }
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = zipName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    setDownloadNotice({
      title: "ダウンロード完了",
      message: `${zipName} のダウンロードを開始しました。`,
    });
  };

  const downloadSurrogateArtifactsByKind = async (job: SurrogateJob, kind: "image" | "model") => {
    const targets = job.artifacts.filter((artifact) => artifact.kind === kind);
    if (targets.length === 0) return;
    try {
      for (const artifact of targets) {
        const payload = await fetchJobArtifact(artifact.download_url, artifact.name);
        const filename = `${sanitizeFilePart(job.uploadName.replace(/\\.csv$/i, ""))}__${sanitizeFilePart(activeSubtool)}__${sanitizeFilePart(payload.filename)}`;
        if (await saveToSelectedFolder(filename, payload.bytes)) {
          continue;
        }
        const blob = new Blob([payload.bytes], { type: payload.contentType });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
      }
      setDownloadNotice({
        title: "ダウンロード完了",
        message: kind === "image" ? "画像ファイル（.png）を保存しました。" : "モデルファイル（.pt）を保存しました。",
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : "成果物ダウンロードに失敗しました。";
      setErrorText(message);
    }
  };

  const renderField = (field: ConfigField) => {
    const value = activeConfig[field.key] ?? field.default;
    const currentColumnsRaw =
      (activeConfig.columns as unknown[]) ??
      autoColumnsByTool[activeTool] ??
      (Array.isArray(field.default) ? field.default : []);
    const currentColumns = Array.isArray(currentColumnsRaw)
      ? currentColumnsRaw.map((v) => String(v)).filter((v) => v !== "")
      : [];

    if (field.key === "columns") {
      const editableColumns = Array.isArray(value)
        ? value.map((v) => String(v))
        : currentColumns;

      const updateColumnName = (index: number, next: string) => {
        const nextColumns = [...editableColumns];
        nextColumns[index] = next;
        setConfigValue(field.key, nextColumns);
      };

      const addColumn = () => {
        setConfigValue(field.key, [...editableColumns, ""]);
      };

      const removeColumn = (index: number) => {
        const nextColumns = editableColumns.filter((_, idx) => idx !== index);
        setConfigValue(field.key, nextColumns);
      };

      return (
        <div className="space-y-2 rounded-md border border-slate-300 bg-slate-50 p-2">
          {editableColumns.length === 0 && (
            <p className="text-xs text-slate-500">CSVアップロード時に自動取得されます。</p>
          )}
          {editableColumns.map((col, index) => (
            <div key={`${field.key}-edit-${index}`} className="flex items-center gap-2">
              <input
                type="text"
                value={col}
                onChange={(e) => updateColumnName(index, e.target.value)}
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
              />
              <button
                type="button"
                onClick={() => removeColumn(index)}
                className="rounded-md border border-slate-300 px-2 py-1 text-xs"
              >
                削除
              </button>
            </div>
          ))}
          <button
            type="button"
            onClick={addColumn}
            className="rounded-md border border-slate-300 px-3 py-1 text-xs"
          >
            列を追加
          </button>
        </div>
      );
    }

    if (field.key === "input_column" || field.key === "output_column") {
      return (
        <select
          value={String(value)}
          onChange={(e) => setConfigValue(field.key, e.target.value)}
          className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm"
        >
          <option value="">未選択</option>
          {currentColumns.map((col, index) => (
            <option key={`${field.key}-option-${index}-${col}`} value={col}>
              {col}
            </option>
          ))}
        </select>
      );
    }

    if (field.key === "input_columns" || field.key === "output_columns") {
      const selectedValues = Array.isArray(value) ? value.map((v) => String(v)) : [];
      return (
        <div className="space-y-1 rounded-md border border-slate-300 bg-white p-2">
          {currentColumns.length === 0 && (
            <p className="text-xs text-slate-500">CSV列名一覧が未取得です。</p>
          )}
          {currentColumns.map((col, index) => (
            <label key={`${field.key}-${index}-${col}`} className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={selectedValues.includes(col)}
                onChange={(e) => {
                  const next = e.target.checked
                    ? [...selectedValues, col]
                    : selectedValues.filter((v) => v !== col);
                  setConfigValue(field.key, next);
                }}
              />
              <span>{col}</span>
            </label>
          ))}
        </div>
      );
    }
    if (field.type === "bool") {
      return <input type="checkbox" checked={Boolean(value)} onChange={(e) => setConfigValue(field.key, e.target.checked)} className="h-4 w-4" />;
    }
    if (field.type === "int" || field.type === "float") {
      return (
        <input
          type="number"
          step={field.type === "int" ? 1 : "any"}
          value={Number.isFinite(Number(value)) ? Number(value) : Number(field.default)}
          onChange={(e) => {
            const raw = e.target.value;
            if (raw === "") return setConfigValue(field.key, field.default);
            setConfigValue(field.key, field.type === "int" ? parseInt(raw, 10) : parseFloat(raw));
          }}
          className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm"
        />
      );
    }
    if (field.type === "list") {
      const currentList = Array.isArray(value)
        ? value
        : Array.isArray(field.default)
          ? field.default
          : [];
      const defaultList = Array.isArray(field.default) ? field.default : [];
      const sample = currentList[0] ?? defaultList[0];
      const itemType: "number" | "string" = typeof sample === "number" ? "number" : "string";

      const updateListItem = (index: number, next: string) => {
        const nextList = [...currentList];
        if (itemType === "number") {
          const parsed = Number(next);
          nextList[index] = Number.isFinite(parsed) ? parsed : 0;
        } else {
          nextList[index] = next;
        }
        setConfigValue(field.key, nextList);
      };

      const addListItem = () => {
        const nextList = [...currentList, itemType === "number" ? 0 : ""];
        setConfigValue(field.key, nextList);
      };

      const removeListItem = (index: number) => {
        const nextList = currentList.filter((_, idx) => idx !== index);
        setConfigValue(field.key, nextList);
      };

      return (
        <div className="space-y-2">
          {currentList.map((item, index) => (
            <div key={`${field.key}-${index}`} className="flex items-center gap-2">
              <input
                type={itemType === "number" ? "number" : "text"}
                step={itemType === "number" ? "any" : undefined}
                value={String(item)}
                onChange={(e) => updateListItem(index, e.target.value)}
                className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm"
              />
              <button
                type="button"
                onClick={() => removeListItem(index)}
                className="rounded-md border border-slate-300 px-2 py-1 text-xs"
              >
                削除
              </button>
            </div>
          ))}
          <button
            type="button"
            onClick={addListItem}
            className="rounded-md border border-slate-300 px-3 py-1 text-xs"
          >
            要素を追加
          </button>
        </div>
      );
    }
    return <input type="text" value={String(value)} onChange={(e) => setConfigValue(field.key, e.target.value)} className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm" />;
  };

  return (
    <div className="flex min-h-screen bg-slate-100">
      <aside className="w-72 bg-[#001b3a] p-4">
        <h2 className="mb-4 text-lg font-bold text-white">解析ツール</h2>
        <div className="space-y-1">
          {analyses.map((a) => {
            const isActive = activeTool === a.analysis_id;
            return (
              <button
                key={a.analysis_id}
                type="button"
                onClick={() => setActiveTool(a.analysis_id)}
                className={`relative w-full rounded-md px-3 py-2 text-left text-sm font-semibold transition ${isActive ? "bg-[#1890ff]/20 text-white" : "text-[#b7bdc6] hover:bg-white/5"}`}
              >
                {isActive && <span className="absolute left-0 top-0 h-full w-1 rounded-l-md bg-[#1890ff]" />}
                <span className="pl-2">{TOOL_LABEL[a.analysis_id]}</span>
              </button>
            );
          })}
        </div>
      </aside>

      <main className="flex-1 p-6 md:p-8">
        <div className="mx-auto max-w-7xl rounded-2xl border border-slate-200 bg-white p-6 shadow-sm md:p-8">
          <div className="flex items-center justify-between gap-3">
            <h1 className="text-2xl font-bold tracking-tight md:text-3xl">松本研究室 - 解析ソフト</h1>
            <a
              href="https://github.com/baberuboburu/ResearchAnaliticsWebUI"
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-md border border-slate-300 bg-white px-3 py-1 text-sm font-semibold text-slate-700 hover:bg-slate-50"
            >
              ヘルプ
            </a>
          </div>
          {errorText && <p className="mt-2 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">{errorText}</p>}

          <section className="mt-6">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-100 bg-cyan-50 px-4 py-3">
              <div className="flex flex-wrap items-center gap-3">
                {activeTool === "surrogate-model" && (
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setSurrogateMode("train")}
                      className={`rounded-md px-3 py-1 text-sm font-semibold ${surrogateMode === "train" ? "bg-[#1890ff] text-white" : "border border-slate-300 bg-white text-slate-700"}`}
                    >
                      学習
                    </button>
                    <button
                      type="button"
                      onClick={() => setSurrogateMode("test")}
                      className={`rounded-md px-3 py-1 text-sm font-semibold ${surrogateMode === "test" ? "bg-[#1890ff] text-white" : "border border-slate-300 bg-white text-slate-700"}`}
                    >
                      テスト
                    </button>
                  </div>
                )}
                <div className="flex flex-wrap gap-2">
                {(analyses.find((a) => a.analysis_id === activeTool)?.subtools ?? []).map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setActiveSubtoolByTool((prev) => ({ ...prev, [activeTool]: s.id }))}
                    className={`rounded-md px-3 py-1 text-sm font-semibold ${activeSubtoolByTool[activeTool] === s.id ? "bg-[#1890ff] text-white" : "border border-slate-300 bg-white text-slate-700"}`}
                  >
                    {s.label}
                  </button>
                ))}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button type="button" onClick={() => setSettingsOpen(true)} className="rounded-md border border-slate-300 bg-white px-3 py-1 text-sm font-semibold">
                  設定
                </button>
              </div>
            </div>
          </section>

          <section className="mt-6">
            {!isSurrogateTestMode && (
              <div {...getCsvRootProps()} className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-colors ${isCsvDragActive ? "border-cyan-500 bg-cyan-50" : "border-slate-300 bg-slate-50 hover:border-cyan-400 hover:bg-cyan-50"}`}>
                <input {...getCsvInputProps()} />
                <p className="text-base font-semibold">CSVをドラッグ&ドロップ</p>
                <p className="mt-1 text-sm text-slate-600">複数ファイル同時アップロード対応</p>
              </div>
            )}
            {isSurrogateTestMode && (
              <div className="grid gap-3 md:grid-cols-2">
                <div {...getCsvRootProps()} className={`cursor-pointer rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${isCsvDragActive ? "border-cyan-500 bg-cyan-50" : "border-slate-300 bg-slate-50 hover:border-cyan-400 hover:bg-cyan-50"}`}>
                  <input {...getCsvInputProps()} />
                  <p className="text-base font-semibold">テストCSVをアップロード</p>
                  <p className="mt-1 text-sm text-slate-600">解析対象のCSV（複数可）</p>
                </div>
                <div {...getPtRootProps()} className={`cursor-pointer rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${isPtDragActive ? "border-cyan-500 bg-cyan-50" : "border-slate-300 bg-slate-50 hover:border-cyan-400 hover:bg-cyan-50"}`}>
                  <input {...getPtInputProps()} />
                  <p className="text-base font-semibold">モデル（.pt）をアップロード</p>
                  <p className="mt-1 text-sm text-slate-600">{surrogateModelFile ? surrogateModelFile.name : "未選択"}</p>
                </div>
              </div>
            )}
          </section>

          <section className="mt-6">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={startAnalysis}
                disabled={
                  isRunning ||
                  selectedUploadIds.length === 0 ||
                  (isSurrogateTestMode && !surrogateModelFile)
                }
                className="rounded-lg bg-cyan-600 px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                {isRunning ? "解析実行中..." : "解析開始"}
              </button>
              <button
                type="button"
                onClick={() => void cancelAnalysis()}
                disabled={!isRunning}
                className="rounded-lg border border-red-300 px-4 py-2 text-sm font-semibold text-red-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                解析を中断
              </button>
              <button
                type="button"
                onClick={() => {
                  setUploads([]);
                  setSelectedUploadIds([]);
                  setRunResults([]);
                  setSurrogateJobs([]);
                  setSurrogateModelFile(null);
                }}
                disabled={isRunning}
                className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-semibold text-slate-700 disabled:opacity-50"
              >
                一覧クリア
              </button>
              <div className="min-w-56 flex-1">
                <div className="mb-1 flex justify-between text-xs text-slate-600"><span>全体進捗</span><span>{overallProgress}%</span></div>
                <div className="h-2 w-full rounded-full bg-slate-200"><div className="h-2 rounded-full bg-cyan-600 transition-all" style={{ width: `${overallProgress}%` }} /></div>
              </div>
            </div>
          </section>

          <section className="mt-8">
            {activeTool !== "surrogate-model" && (
              <>
                <div className="mb-3 flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-700">解析結果 (PNG)</h2>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void selectDownloadFolder()}
                      className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700"
                    >
                      保存先を選択
                    </button>
                    <span className="max-w-48 truncate text-xs text-slate-500">保存先: {downloadDirName}</span>
                    <button
                      type="button"
                      onClick={() => void downloadAllAsZip()}
                      disabled={allImages.length === 0}
                      className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      一括ダウンロード
                    </button>
                  </div>
                </div>
                {allImages.length === 0 && <p className="text-sm text-slate-500">まだ解析結果はありません。</p>}
                {allImages.length > 0 && (
                  <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                    {allImages.map((image, idx) => (
                      <figure key={`${image.uploadId}-${image.filename}-${idx}`} className="overflow-hidden rounded-lg border border-slate-200 bg-white">
                        <Image src={`data:image/png;base64,${image.data}`} alt={image.filename} width={1200} height={700} unoptimized className="h-auto w-full" />
                        <figcaption className="border-t border-slate-100 px-3 py-2 text-xs text-slate-600">
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate">{image.uploadName} / {image.filename}</span>
                            <button
                              type="button"
                              onClick={() =>
                                void downloadBase64Png(
                                  image.uploadName,
                                  image.filename,
                                  image.data,
                                  image.configSnapshot,
                                )
                              }
                              className="shrink-0 rounded border border-slate-300 px-2 py-1 text-[11px] font-semibold text-slate-700"
                            >
                              ダウンロード
                            </button>
                          </div>
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                )}
              </>
            )}
            {activeTool === "surrogate-model" && (
              <>
                <div className="mb-3 flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-700">
                    {surrogateMode === "train" ? "学習結果 (.pt / .png)" : "テスト結果 (.png)"}
                  </h2>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void selectDownloadFolder()}
                      className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700"
                    >
                      保存先を選択
                    </button>
                    <span className="max-w-48 truncate text-xs text-slate-500">保存先: {downloadDirName}</span>
                  </div>
                </div>
                {activeSurrogateJobs.length === 0 && (
                  <p className="text-sm text-slate-500">
                    まだ{surrogateMode === "train" ? "学習" : "テスト"}ジョブはありません。
                  </p>
                )}
                <div className="space-y-3">
                  {activeSurrogateJobs.map((job) => (
                    <article key={job.job_id} className="rounded-xl border border-slate-200 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold">{job.uploadName}</h3>
                        <span className="text-xs text-slate-500">{job.status}</span>
                      </div>
                      <div className="mt-2 h-2 w-full rounded-full bg-slate-200">
                        <div className="h-2 rounded-full bg-cyan-600 transition-all" style={{ width: `${job.progress ?? 0}%` }} />
                      </div>
                      <div className="mt-2 flex flex-wrap gap-3 text-xs text-slate-600">
                        {job.phase === "train" && (
                          <span>epoch: {job.epoch ?? "-"} / {job.total_epoch ?? "-"}</span>
                        )}
                        <span>MSE: {job.metrics?.mse != null ? Number(job.metrics.mse).toExponential(3) : "-"}</span>
                        {job.phase === "train" && (
                          <span>val_loss: {job.metrics?.val_loss != null ? Number(job.metrics.val_loss).toExponential(3) : "-"}</span>
                        )}
                        <span>{job.phase === "train" ? "test_mse" : "inference_mse"}: {job.metrics?.test_mse != null ? Number(job.metrics.test_mse).toExponential(3) : "-"}</span>
                      </div>
                      {job.artifacts.some((a) => a.kind === "image") && (
                        <div className="mt-3 overflow-hidden rounded-lg border border-slate-200 bg-white">
                          <Image
                            src={`${API_BASE_URL}${job.artifacts.find((a) => a.kind === "image")?.download_url ?? ""}`}
                            alt={`${job.uploadName} preview`}
                            width={1200}
                            height={700}
                            unoptimized
                            className="h-auto w-full"
                          />
                        </div>
                      )}
                      {job.error && <p className="mt-2 text-xs text-red-600">{job.error}</p>}
                      <div className="mt-3 flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void downloadSurrogateArtifactsByKind(job, "image")}
                          disabled={job.status !== "succeeded" || !job.artifacts.some((a) => a.kind === "image")}
                          className="rounded border border-slate-300 px-3 py-1 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          画像
                        </button>
                        <button
                          type="button"
                          onClick={() => void downloadSurrogateArtifactsByKind(job, "model")}
                          disabled={
                            surrogateMode !== "train" ||
                            job.status !== "succeeded" ||
                            !job.artifacts.some((a) => a.kind === "model")
                          }
                          className="rounded border border-slate-300 px-3 py-1 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          モデル
                        </button>
                        <span className="text-xs text-slate-500">{job.artifacts.map((a) => a.name).join(", ")}</span>
                      </div>
                    </article>
                  ))}
                </div>
              </>
            )}
          </section>

          <section className="mt-8 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-700">アップロード一覧（解析対象を選択）</h2>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setSelectedUploadIds(uploads.map((u) => u.id))}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                >
                  すべて選択
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedUploadIds([])}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                >
                  選択解除
                </button>
              </div>
            </div>
            {uploads.length === 0 && <p className="text-sm text-slate-500">アップロード待ちファイルはありません。</p>}
            {uploads.map((item) => (
              <article key={item.id} className="rounded-xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={selectedUploadIds.includes(item.id)}
                      onChange={(e) => {
                        setSelectedUploadIds((prev) =>
                          e.target.checked
                            ? [...prev, item.id]
                            : prev.filter((id) => id !== item.id),
                        );
                      }}
                      className="h-4 w-4"
                    />
                    <h3 className="text-sm font-semibold">{item.file.name}</h3>
                  </div>
                  <p className="text-xs text-slate-500">{item.status === "waiting" ? "アップロード済み" : item.status === "uploading" ? "アップロード中" : item.status === "analyzing" ? "解析中" : item.status === "done" ? "完了" : item.status === "canceled" ? "中断" : "エラー"}</p>
                </div>
                <div className="mt-2 h-2 w-full rounded-full bg-slate-200"><div className={`h-2 rounded-full transition-all ${item.status === "error" ? "bg-red-500" : "bg-emerald-500"}`} style={{ width: `${item.progress}%` }} /></div>
                {item.message && <p className="mt-2 text-xs text-red-600">{item.message}</p>}
              </article>
            ))}
          </section>
        </div>
      </main>

      {settingsOpen && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setSettingsOpen(false)}
        >
          <div
            className="max-h-[85vh] w-full max-w-3xl overflow-auto rounded-xl bg-white p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-lg font-semibold">
                設定: {TOOL_LABEL[activeTool]} / {activeTool === "surrogate-model" ? `${surrogateMode === "train" ? "学習" : "テスト"} / ` : ""}{activeSubtool}
              </h2>
              <button type="button" onClick={() => setSettingsOpen(false)} className="rounded-md border border-slate-300 px-3 py-1 text-sm">閉じる</button>
            </div>
            {columnsField && (
              <div className="mb-4 rounded-lg border border-slate-200 bg-slate-50 p-3">
                <label className="space-y-2">
                  <span className="flex items-center gap-2 text-xs font-semibold text-slate-600">
                    <span>{settingLabel(activeTool, activeSubtool, columnsField.key)}</span>
                    <button
                      type="button"
                      onClick={() =>
                        setInfoModal({
                          title: settingLabel(activeTool, activeSubtool, columnsField.key),
                          description: settingDescription(activeTool, activeSubtool, columnsField.key),
                        })
                      }
                      className="flex h-5 w-5 items-center justify-center rounded-full border border-slate-400 text-[11px] font-bold text-slate-600"
                      aria-label={`${settingLabel(activeTool, activeSubtool, columnsField.key)}の説明`}
                    >
                      i
                    </button>
                  </span>
                  {renderField(columnsField)}
                </label>
                <div className="mt-3 flex items-center gap-2">
                  <input
                    id="fixed-columns-checkbox"
                    type="checkbox"
                    checked={Boolean(fixedColumnsByKey[activeKey])}
                    onChange={(e) =>
                      setFixedColumnsByKey((prev) => ({ ...prev, [activeKey]: e.target.checked }))
                    }
                    className="h-4 w-4"
                  />
                  <label htmlFor="fixed-columns-checkbox" className="text-xs font-semibold text-slate-700">
                    この列名で固定する
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      setInfoModal({
                        title: "この列名で固定する",
                        description:
                          "オンにすると、新しいCSVを同じ解析ツールでアップロードしても、この解析タブの「CSV列名一覧」は自動上書きされません。オフの場合は新規アップロードのたびに自動更新されます。",
                      })
                    }
                    className="flex h-5 w-5 items-center justify-center rounded-full border border-slate-400 text-[11px] font-bold text-slate-600"
                    aria-label="この列名で固定するの説明"
                  >
                    i
                  </button>
                </div>
              </div>
            )}

            <div className="grid gap-3 md:grid-cols-2">
              {nonColumnsFields.map((field) => (
                <label key={field.key} className="space-y-1">
                  <span className="flex items-center gap-2 text-xs font-semibold text-slate-600">
                    <span>{settingLabel(activeTool, activeSubtool, field.key)}</span>
                    <button
                      type="button"
                      onClick={() =>
                        setInfoModal({
                          title: settingLabel(activeTool, activeSubtool, field.key),
                          description: settingDescription(activeTool, activeSubtool, field.key),
                        })
                      }
                      className="flex h-5 w-5 items-center justify-center rounded-full border border-slate-400 text-[11px] font-bold text-slate-600"
                      aria-label={`${settingLabel(activeTool, activeSubtool, field.key)}の説明`}
                    >
                      i
                    </button>
                  </span>
                  {renderField(field)}
                </label>
              ))}
              {nonColumnsFields.length === 0 && !columnsField && (
                <p className="text-sm text-slate-500">設定項目がありません。</p>
              )}
            </div>
          </div>
        </div>
      )}

      {theoryOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setTheoryOpen(false)}
        >
          <div
            className="max-h-[85vh] w-full max-w-3xl overflow-auto rounded-xl bg-white p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-base font-semibold">理論: サロゲートモデル</h3>
              <button type="button" onClick={() => setTheoryOpen(false)} className="rounded-md border border-slate-300 px-2 py-1 text-xs">
                閉じる
              </button>
            </div>
            <div className="mb-4 flex gap-2">
              <button type="button" onClick={() => setTheoryTab("mlp")} className={`rounded-md px-3 py-1 text-sm ${theoryTab === "mlp" ? "bg-[#1890ff] text-white" : "border border-slate-300"}`}>
                MLP
              </button>
              <button type="button" onClick={() => setTheoryTab("transformer")} className={`rounded-md px-3 py-1 text-sm ${theoryTab === "transformer" ? "bg-[#1890ff] text-white" : "border border-slate-300"}`}>
                Transformer
              </button>
            </div>
            {theoryTab === "mlp" && (
              <div className="space-y-2 text-sm leading-6 text-slate-700">
                <p>多層パーセプトロンは、層ごとに h^(l)=φ(W^(l)h^(l-1)+b^(l)) を適用して非線形写像を学習します。</p>
                <p>回帰では MSE = (1/N) Σ ||ŷ_i - y_i||² を最小化し、Adamで重みを更新します。</p>
                <p>Dropoutは学習時の汎化向上に有効で、早期終了（patience, min_delta）で過学習を抑制します。</p>
              </div>
            )}
            {theoryTab === "transformer" && (
              <div className="space-y-2 text-sm leading-6 text-slate-700">
                <p>自己注意は Attention(Q,K,V)=softmax(QKᵀ/√d_k)V で定義され、系列内依存を直接モデル化します。</p>
                <p>Multi-Head Attention と残差接続・LayerNormを積層し、最終時刻トークンから回帰ヘッドで出力を予測します。</p>
                <p>時系列窓長 sl、予測長 fl を使って系列学習し、評価はMSEを用います。</p>
              </div>
            )}
          </div>
        </div>
      )}

      {infoModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setInfoModal(null)}
        >
          <div
            className="w-full max-w-lg rounded-xl bg-white p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-base font-semibold">{infoModal.title}</h3>
              <button
                type="button"
                onClick={() => setInfoModal(null)}
                className="rounded-md border border-slate-300 px-2 py-1 text-xs"
              >
                閉じる
              </button>
            </div>
            <p className="text-sm leading-6 text-slate-700">{infoModal.description}</p>
          </div>
        </div>
      )}

      {downloadNotice && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/40 p-4"
          onClick={() => setDownloadNotice(null)}
        >
          <div
            className="w-full max-w-md rounded-xl bg-white p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-base font-semibold">{downloadNotice.title}</h3>
              <button
                type="button"
                onClick={() => setDownloadNotice(null)}
                className="rounded-md border border-slate-300 px-2 py-1 text-xs"
              >
                閉じる
              </button>
            </div>
            <p className="text-sm leading-6 text-slate-700">{downloadNotice.message}</p>
          </div>
        </div>
      )}

      {formatModal.open && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-black/40 p-4"
          onClick={() => setFormatModal({ open: false, message: "" })}
        >
          <div
            className="w-full max-w-md rounded-xl bg-white p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-base font-semibold">CSVフォーマットエラー</h3>
              <button
                type="button"
                onClick={() => setFormatModal({ open: false, message: "" })}
                className="rounded-md border border-slate-300 px-2 py-1 text-xs"
              >
                閉じる
              </button>
            </div>
            <p className="text-sm leading-6 text-slate-700">{formatModal.message}</p>
          </div>
        </div>
      )}
    </div>
  );
}
