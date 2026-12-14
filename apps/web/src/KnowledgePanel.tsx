import { useEffect, useState } from "react";
import { api, post } from "./api";
import { BookOpen, Search, Check, X } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export type Citation = {
  id?: string;
  grade?: string;
  doc_id?: string;
  run_id?: string;
  title: string;
  page_start?: number | null;
  page_end?: number | null;
  section?: string;
  excerpt: string;
  source_url?: string;
  confidence?: string;
  weak_evidence?: boolean;
  mechanism_status?: string;
};
export const confidenceLabels: Record<string, string> = {
  high: "较强匹配",
  medium: "需核对",
  low: "证据较弱",
};
const directionLabels: Record<string, string> = {
  increase: "物理量增加",
  decrease: "物理量降低",
  rapid_increase: "快速升高",
  above_specification: "超过规格上限",
  below_specification: "低于规格下限",
};
const statusLabels: Record<string, string> = {
  approved: "已审核",
  needs_edit: "待修改",
  draft_grounded: "有出处 · 待审核",
};
export function CitationDrawer({
  citation,
  close,
}: {
  citation: Citation;
  close: () => void;
}) {
  return (
    <div className="citation-overlay" onClick={close}>
      <aside
        className="citation-drawer"
        role="dialog"
        aria-label="文献证据原文"
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <span className="eyebrow">
            可追溯证据 · {citation.grade || "B"} 级
          </span>
          <button aria-label="关闭引用" onClick={close}>
            <X size={18} />
          </button>
        </header>
        <h2>{citation.title}</h2>
        <p className="muted">
          {citation.doc_id}{" "}
          {citation.page_start
            ? `· PDF 第 ${citation.page_start} 页`
            : citation.run_id
              ? "· 已核验实验档案"
              : "· 原文无 PDF 页码"}
        </p>
        {citation.section && <p>{citation.section}</p>}
        {citation.weak_evidence && (
          <p className="evidence-notice">
            本地文献直接证据较弱，请结合原文适用范围审阅。
          </p>
        )}
        {citation.mechanism_status && (
          <span className="tag">{statusLabels[citation.mechanism_status]}</span>
        )}
        <h3>引用片段</h3>
        <div className="source-excerpt">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>
            {citation.excerpt}
          </ReactMarkdown>
        </div>
        {citation.doc_id && (
          <a
            className="source-link"
            href={`/api/knowledge/documents/${citation.doc_id}/file${citation.page_start ? "#page=" + citation.page_start : ""}`}
            target="_blank"
            rel="noreferrer"
          >
            打开本地原文
            {citation.page_start ? ` · 第 ${citation.page_start} 页` : ""} ↗
          </a>
        )}
      </aside>
    </div>
  );
}

export default function KnowledgePanel({
  openCitation,
  notify,
}: {
  openCitation: (c: Citation) => void;
  notify: (s: string) => void;
}) {
  const [view, setView] = useState("search"),
    [query, setQuery] = useState(""),
    [scope, setScope] = useState("battery"),
    [busy, setBusy] = useState(false);
  const [result, setResult] = useState<any>(null),
    [terms, setTerms] = useState<any[]>([]),
    [mechanisms, setMechanisms] = useState<any[]>([]),
    [filter, setFilter] = useState(""),
    [notes, setNotes] = useState<Record<string, string>>({});
  useEffect(() => {
    Promise.all([
      api<any[]>("/knowledge/terms"),
      api<any[]>("/knowledge/mechanisms"),
    ])
      .then(([t, m]) => {
        setTerms(t);
        setMechanisms(m);
      })
      .catch((e) => notify(String(e)));
  }, []);
  async function search() {
    if (!query.trim() || busy) return;
    setBusy(true);
    try {
      setResult(
        await post("/knowledge/search", {
          query,
          scope,
          mode: "hybrid_rerank",
        }),
      );
    } catch (e) {
      notify(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function review(id: string, status: string) {
    setBusy(true);
    try {
      const item = await post<any>(`/knowledge/mechanisms/${id}/review`, {
        status,
        note: notes[id] || "",
      });
      setMechanisms((rows) => rows.map((r) => (r.id === id ? item : r)));
    } catch (e) {
      notify(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="knowledge-panel">
      <div className="section-heading">
        <h3>
          <BookOpen size={16} /> 知识与机理
        </h3>
        <span className="tag">本地证据</span>
      </div>
      <div className="segmented knowledge-nav">
        {[
          ["search", "文献搜索"],
          ["terms", `术语 ${terms.length}`],
          ["mechanisms", `机理审核 ${mechanisms.length}`],
        ].map(([key, label]) => (
          <button
            key={key}
            className={view === key ? "active" : ""}
            onClick={() => setView(key)}
          >
            {label}
          </button>
        ))}
      </div>
      {view==="terms" && !terms.length && <p className="muted">本地术语库尚无条目。可按安装说明导入词表，实验无需等待。</p>}
      {view==="mechanisms" && !mechanisms.length && <p className="muted">本地机理库尚无条目。请先按安装说明导入机理和对应文献。</p>}
      {view === "search" ? (
        <>
          <form
            className="knowledge-search"
            onSubmit={(e) => {
              e.preventDefault();
              search();
            }}
          >
            <label>
              搜索范围
              <select
                aria-label="知识搜索范围"
                value={scope}
                onChange={(e) => setScope(e.target.value)}
              >
                <option value="battery">电池领域</option>
                <option value="methodology">算法方法</option>
                <option value="all">全部</option>
              </select>
            </label>
            <input
              aria-label="文献检索问题"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="例如：SHAP 归因与物理变化方向"
            />
            <button disabled={busy || !query.trim()} className="primary">
              <Search size={14} />
              {busy ? "正在检索…" : "查找文献"}
            </button>
          </form>
          <p className="muted">
            检索等级表示匹配线索，不是结论正确率。中低等级仍保留片段供审阅。
          </p>
          {result && (
            <>
              <p className="evidence-notice">{result.reason}</p>
              {result.hits.map((h: any) => (
                <button
                  className="source-card"
                  key={h.chunk_id}
                  onClick={() =>
                    openCitation({
                      grade: "B",
                      ...h,
                      excerpt: h.text,
                      confidence: result.confidence,
                      weak_evidence: result.weak_evidence,
                    })
                  }
                >
                  <span className={"confidence " + result.confidence}>
                    {confidenceLabels[result.confidence]}
                  </span>
                  <h4>{h.title}</h4>
                  <small>
                    {h.layer === "L2_method"
                      ? "算法方法"
                      : h.layer === "L1"
                        ? "数据与协议"
                        : "电池研究"}{" "}
                    ·{" "}
                    {h.page_start ? `PDF 第 ${h.page_start} 页` : "无 PDF 页码"}
                  </small>
                  <p>{h.text.slice(0, 230)}…</p>
                  <span className="source-link">查看原文片段 ↗</span>
                </button>
              ))}
              {result.degraded && (
                <div>
                  <h4>当前可用的本地知识</h4>
                  {result.fallback_terms.map((t: any) => (
                    <p key={t.term_id}>
                      {t.zh}：{t.note}
                    </p>
                  ))}
                  {result.fallback_mechanisms.map((m: any) => (
                    <p key={m.id}>
                      {m.feature}：{m.mechanism}
                    </p>
                  ))}
                  <button onClick={() => setView("terms")}>打开术语速查</button>
                </div>
              )}
            </>
          )}
        </>
      ) : (
        <>
          <input
            className="knowledge-filter"
            aria-label="筛选本地知识"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="按中文、缩写或特征名称筛选"
          />
          {view === "terms"
            ? terms
                .filter((t) =>
                  JSON.stringify(t)
                    .toLowerCase()
                    .includes(filter.toLowerCase()),
                )
                .map((t) => (
                  <article className="term-card" key={t.term_id}>
                    <h4>
                      {t.zh} <span>{t.abbr}</span>
                    </h4>
                    <small>{t.en}</small>
                    <p>{t.note}</p>
                    {t.synonyms && (
                      <small>同义词：{t.synonyms.replaceAll(";", " · ")}</small>
                    )}
                  </article>
                ))
            : mechanisms
                .filter((m) =>
                  JSON.stringify(m)
                    .toLowerCase()
                    .includes(filter.toLowerCase()),
                )
                .map((m) => (
                  <article className="mechanism-card" key={m.id}>
                    <div className="section-heading">
                      <h4>
                        {m.aliases.find((a: string) =>
                          /[\u4e00-\u9fff]/.test(a),
                        ) || m.feature}
                      </h4>
                      <span className={"review-state " + m.status}>
                        {statusLabels[m.status]}
                      </span>
                    </div>
                    <p className="mechanism-direction">
                      {directionLabels[m.direction] || m.direction} ·{" "}
                      {m.chemistry
                        .map((c: string) => (c === "general" ? "通用" : c))
                        .join(" / ")}
                      <small>物理变化方向，独立于 SHAP 正负号</small>
                    </p>
                    <p>{m.mechanism}</p>
                    <p className="muted">适用边界：{m.boundary}</p>
                    {(m.sources?.length ? m.sources : [m.source]).map((source: Citation, index: number) => <div key={index}>
                    <button
                      className="source-reference"
                      onClick={() =>
                        openCitation({
                          grade: m.status === "approved" ? "B" : "C",
                          ...source,
                          title: source.title || m.feature,
                          mechanism_status: m.status,
                          weak_evidence: m.status !== "approved",
                        })
                      }
                    >
                      {source.doc_id} · PDF 第 {source.page_start} 页 ↗
                    </button>
                    <blockquote>{source.excerpt}</blockquote>
                    </div>)}
                    {m.reviews?.length > 0 && (
                      <p className="review-note">
                        最近审核：{m.reviews.at(-1).note || "未填写备注"}
                        <small>
                          {new Date(m.reviews.at(-1).at).toLocaleString()}
                        </small>
                      </p>
                    )}
                    <input
                      aria-label={`审核备注 ${m.id}`}
                      value={notes[m.id] || ""}
                      onChange={(e) =>
                        setNotes({ ...notes, [m.id]: e.target.value })
                      }
                      placeholder="简短审核备注（可选）"
                    />
                    <div className="review-actions">
                      <button
                        disabled={busy}
                        onClick={() => review(m.id, "approved")}
                      >
                        <Check size={14} />
                        审核通过
                      </button>
                      <button
                        disabled={busy}
                        onClick={() => review(m.id, "needs_edit")}
                      >
                        标记待改
                      </button>
                    </div>
                  </article>
                ))}
        </>
      )}
    </div>
  );
}
