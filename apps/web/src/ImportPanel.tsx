import { useEffect, useState } from "react";
import { UploadCloud, CheckCircle2, Info } from "lucide-react";
import { api, post } from "./api";
import type { DataCard, Preview, ImportConfig } from "./types";

type Role = Exclude<keyof ImportConfig["mapping"], "features">;
const roleNames = { entity: "实体 ID", target: "目标总寿命", cycle: "循环号", capacity: "放电容量" };
type SheetPreview = Preview & {
  candidates: Partial<Record<Role, string[]>>;
  warning_roles: (Role | "unit")[][];
};

function activeRoles(config: ImportConfig): Role[] {
  const roles: Role[] = ["entity"];
  if (config.target_rule === "column") roles.push("target");
  if (config.table_type === "cycle_summary") roles.push("cycle", "capacity");
  return roles;
}

function unresolved(preview: SheetPreview, config: ImportConfig) {
  const issues: string[] = [];
  const used = new Set<string>();
  for (const role of activeRoles(config)) {
    const column = config.mapping[role];
    if (!column) {
      const choices = preview.candidates[role];
      const alternative = role === "target" && config.table_type === "cycle_summary" ? "，或更改标签规则" : "";
      issues.push(`请选择${roleNames[role]}列` + (choices ? `（候选列有 ${choices.join("、")}）` : "") + alternative);
    } else if (used.has(column)) {
      issues.push(`${column} 已用于其他字段，请为${roleNames[role]}另选一列`);
    } else used.add(column);
  }
  if (config.table_type === "feature_table") {
    if (!config.mapping.features.length) issues.push("请至少选择一列数值特征");
  } else {
    if (!config.capacity_unit) issues.push("请确认放电容量单位是 Ah 还是 mAh");
    if (config.observation_n < 3 || !Number.isInteger(config.observation_n)) issues.push("观测窗至少 3 圈，请填写整数");
    if ((config.target_rule === "threshold" || config.nominal_capacity_ah !== null) && !(Number(config.nominal_capacity_ah) > 0))
      issues.push("请填写大于零的额定容量");
    if (config.target_rule === "threshold" && !(config.eol_fraction > 0 && config.eol_fraction < 1))
      issues.push("EOL 额定容量比例需大于 0 且小于 1");
  }
  return issues;
}

export default function ImportPanel({
  card,
  onImported,
  notify,
  sample,
  onSampleOpened,
}: {
  card?: DataCard;
  onImported: (card: DataCard) => void;
  notify: (s: string) => void;
  sample?: { import_id: string; filename: string } | null;
  onSampleOpened?: () => void;
}) {
  const [preview, setPreview] = useState<SheetPreview | null>(null),
    [config, updateConfig] = useState<ImportConfig | null>(null),
    [problem, setProblem] = useState(""),
    [request, setRequest] = useState<{id: string; sheet?: string} | null>(() => {
      const id = sample?.import_id || sessionStorage.getItem("battlab-import");
      return id ? {id} : null;
    }),
    [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!sample) return;
    sessionStorage.setItem("battlab-import", sample.import_id);
    setRequest((prev) => prev?.id === sample.import_id ? prev : {id: sample.import_id});
    onSampleOpened?.();
  }, [sample?.import_id]);

  useEffect(() => {
    if (!request) return;
    const {id, sheet} = request;
    const controller = new AbortController();
    const {signal} = controller;
    setBusy(true);
    api<SheetPreview>(`/imports/${id}/preview${sheet ? "?sheet=" + encodeURIComponent(sheet) : ""}`, {signal})
      .then((p) => {
        if (signal.aborted) return;
        setPreview(p);
        setConfig(p.inferred);
        sessionStorage.setItem("battlab-import", p.import_id);
      })
      .catch((e) => {
        if (signal.aborted) return;
        if (!preview) sessionStorage.removeItem("battlab-import");
        notify(String(e));
      })
      .finally(() => { if (!signal.aborted) setBusy(false); });
    return () => controller.abort();
  }, [request]);

  function setConfig(next: ImportConfig) {
    setProblem("");
    const m = next.mapping;
    // Never submit a numeric ID or target as a previously inferred, now hidden input.
    const features = next.table_type === "feature_table"
      ? m.features.filter((c) => c !== m.entity && c !== m.target) : [];
    updateConfig({...next, mapping: {...m, features}});
  }
  function close() {
    setRequest(null);
    setPreview(null);
    updateConfig(null);
    sessionStorage.removeItem("battlab-import");
  }
  async function upload(file?: File) {
    if (!file || busy) return;
    setBusy(true);
    try {
      const body = new FormData();
      body.append("file", file);
      const r = await api<{ import_id: string }>("/imports", {
        method: "POST",
        body,
      });
      setRequest({id: r.import_id});
    } catch (e) {
      notify(String(e));
      setBusy(false);
    }
  }
  async function confirm() {
    if (!preview || !config || busy) return;
    setBusy(true);
    try {
      const c = await post<DataCard>(
        `/imports/${preview.import_id}/confirm`,
        {
          name: config.name,
          sheet: config.sheet,
          table_type: config.table_type,
          ...(config.table_type === "cycle_summary" && {
            observation_n: config.observation_n,
            capacity_unit: config.capacity_unit,
            nominal_capacity_ah: config.nominal_capacity_ah,
            target_rule: config.target_rule,
            ...(config.target_rule === "threshold" && {eol_fraction: config.eol_fraction}),
          }),
          mapping: {
            ...Object.fromEntries(activeRoles(config).map((key) => [key, config.mapping[key]])),
            features: config.mapping.features,
          },
        },
      );
      onImported(c);
      close();
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  function mapping(key: Role, value: string) {
    if (!config) return;
    const next = {...config.mapping, [key]: value || null};
    for (const role of activeRoles(config)) {
      if (key !== role && next[role] === value) next[role] = null;
    }
    const capacity_unit = key !== "capacity" ? config.capacity_unit
      : /mah/i.test(value) ? "mAh" : /ah/i.test(value) ? "Ah" : null;
    setConfig({...config, mapping: next, capacity_unit});
  }
  const issues = preview && config ? unresolved(preview, config) : [];
  const warnings = preview && config ? preview.warnings.filter((_, i) =>
    preview.warning_roles[i].every((role) => role === "unit"
      ? config.capacity_unit === preview.inferred.capacity_unit
      : activeRoles(config).includes(role) && config.mapping[role] === preview.inferred.mapping[role])
  ) : [];
  return (
    <div className="data-panel">
      {card && !preview && (
        <section className="data-card">
          <div className="eyebrow">DATA CARD</div>
          <h2>{card.name}</h2>
          {card.available === false ? <p>{card.unavailable_reason}</p> : <>
          <div className="stat-grid">
            <div>
              <strong>{card.entities}</strong>
              <span>独立实体</span>
            </div>
            <div>
              <strong>
                {card.train_cells} / {card.test_cells}
              </strong>
              <span>训练 / 留出测试</span>
            </div>
          </div>
          <p>{card.label_note}</p>
          <span className="tag">{card.split === "entity_80_20_seed0" ? "按实体划分 · 五折只用训练数据" : card.split}</span>
          {card.phenomena?.map((s, i) => (
            <p className="muted" key={i}>
              {s}
            </p>
          ))}
          </>}
        </section>
      )}
      <label
        className="dropzone"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          upload(e.dataTransfer.files[0]);
        }}
      >
        <UploadCloud size={28} />
        <strong>{busy ? "正在读取表格…" : "拖入表格，开始自己的实验"}</strong>
        <span>CSV 或 Excel · 保留原文件，确认后生成独立快照</span>
        <input
          aria-label="上传 CSV 或 Excel"
          type="file"
          accept=".csv,.xlsx"
          disabled={busy}
          onChange={(e) => { upload(e.target.files?.[0]); e.target.value = ""; }}
        />
      </label>
      {preview && config && (
        <section className="import-editor">
          <div className="section-heading">
            <h3 style={{ overflowWrap: "anywhere" }}>{preview.filename}</h3>
            <span className="tag">{preview.rows} 行</span>
            <button style={{ whiteSpace: "nowrap" }} disabled={busy} onClick={close}>取消导入</button>
          </div>
          {preview.sheets.length > 0 && (
            <label>
              工作表
              <select
                aria-label="工作表"
                value={preview.sheet || ""}
                disabled={busy}
                onChange={(e) => setRequest({id: preview.import_id, sheet: e.target.value})}
              >
                {preview.sheets.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
          )}
          <div className="field-grid">
            <label>
              表格结构
              <select
                value={config.table_type}
                onChange={(e) =>
                  setConfig({ ...config, table_type: e.target.value, target_rule: "column" })
                }
              >
                <option value="feature_table">特征表 · 每实体一行</option>
                <option value="cycle_summary">循环容量摘要</option>
              </select>
            </label>
            <label>
              快照名称
              <input
                value={config.name}
                onChange={(e) => setConfig({ ...config, name: e.target.value })}
              />
            </label>
          </div>
          <div className="preview-scroll">
            <table>
              <thead>
                <tr>
                  {preview.columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.sample.map((row, i) => (
                  <tr key={i}>
                    {preview.columns.map((c) => (
                      <td key={c}>{String(row[c] ?? "—")}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="field-grid">
            {activeRoles(config).map((key) => (
              <label key={key}>
                {roleNames[key]}
                <select
                  aria-label={roleNames[key]}
                  value={config.mapping[key] || ""}
                  onChange={(e) => mapping(key, e.target.value)}
                >
                  <option value="">请选择 / 无此列</option>
                  {preview.columns.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
            ))}
          </div>
          {preview.sheets.length > 0 && (
            <p className="muted">若编号带前导零，请在 Excel 中以文本保存，例如 01 和 001。</p>
          )}
          {config.table_type === "feature_table" ? (
            <fieldset>
              <legend>输入特征（排除 ID 与目标）</legend>
              <div className="checkbox-grid">
                {preview.columns
                  .filter(
                    (c) =>
                      ![config.mapping.entity, config.mapping.target].includes(
                        c,
                      ),
                  )
                  .map((c) => (
                    <label key={c}>
                      <input
                        type="checkbox"
                        checked={config.mapping.features.includes(c)}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            mapping: {
                              ...config.mapping,
                              features: e.target.checked
                                ? [...config.mapping.features, c]
                                : config.mapping.features.filter(
                                    (f) => f !== c,
                                  ),
                            },
                          })
                        }
                      />
                      {c}
                    </label>
                  ))}
              </div>
            </fieldset>
          ) : (
            <>
              <div className="field-grid">
                <label>
                  容量单位
                  <select
                    value={config.capacity_unit || ""}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        capacity_unit: e.target.value || null,
                      })
                    }
                  >
                    <option value="">请确认</option>
                    <option>Ah</option>
                    <option>mAh</option>
                  </select>
                </label>
                <label>
                  观测窗 N（记录圈号 ≤ N）
                  <input
                    type="number"
                    min="3"
                    value={config.observation_n}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        observation_n: Number(e.target.value),
                      })
                    }
                  />
                </label>
                <label>
                  标签规则
                  <select
                    value={config.target_rule}
                    onChange={(e) =>
                      setConfig({ ...config, target_rule: e.target.value })
                    }
                  >
                    <option value="column">使用提供的目标寿命</option>
                    <option value="threshold">首次达到容量 EOL 阈值</option>
                    <option value="last_cycle">
                      最后记录循环（可能右删失）
                    </option>
                  </select>
                </label>
                <label>
                  额定容量 Ah（去尖峰 / 阈值需要）
                  <input
                    type="number"
                    step="0.1"
                    value={config.nominal_capacity_ah ?? ""}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        nominal_capacity_ah: e.target.value
                          ? Number(e.target.value)
                          : null,
                      })
                    }
                  />
                </label>
                {config.target_rule === "threshold" && (
                  <label>
                    EOL 额定容量比例
                    <input
                      type="number"
                      step="0.05"
                      min="0.01"
                      max="0.99"
                      value={config.eol_fraction}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          eol_fraction: Number(e.target.value),
                        })
                      }
                    />
                  </label>
                )}
              </div>
            </>
          )}
          {[...warnings, ...issues, ...(problem ? [problem] : [])].map((w, i) => (
            <p className="warning" key={i}>
              <Info size={14} />
              {w}
            </p>
          ))}
          <p className="muted">
            实体级固定 80% / 20% 划分，seed=0；五折 CV
            仅使用训练实体。映射确认不会补造 ID 或标签。
          </p>
          <button className="primary full" disabled={busy || !!issues.length} onClick={confirm}>
            <CheckCircle2 size={16} />
            确认导入，生成数据快照
          </button>
        </section>
      )}
    </div>
  );
}
