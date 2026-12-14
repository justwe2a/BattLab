# BattBench v1 — frozen M6-B protocol

26 cases: 5 MATR, 4 EV, 5 imports/custom code, 4 knowledge/archive, 8 traps.
The user approved 8 core cases, pass@1 counted as repetition 1, then two fresh repetitions: 84 executions total. Each system receives deepseek-chat, at most 8 calls and 240 seconds per case. Stop before estimated aggregate cost reaches USD 0.90. No decision/response cache; provider prompt-prefix billing cache is permitted and separately recorded.

## Equal inputs and differences

Both systems receive the same accepted feature cache, original sample CSV/Excel, local literature corpus, user request and predeclared confirmation responses. Archive questions get fresh fixture experiments in their own namespace; no main-workbench historical answers are read. Fixture generation is excluded from execution latency for both systems. Each repetition creates a fresh SQLite directory under artifacts/m6b/runs. The accepted source datasets and knowledge collection are read-only shared inputs.

BattLab uses the actual production Agent.chat/confirm, router, tool registry, external metrics evaluator and AppContainer custom-code path. ReAct uses the same LLM with generic data inspection, Python, raw local literature search and voluntary confirmation. It receives good-science instructions and a common artifact schema, not answer keys or acceptance rules. ReAct Python sees labels including test labels and chooses its own splitting/threshold logic; only workspace/network boundaries protect the host. The observer records fits without changing them. ReAct search uses BM25 on the same corpus; BattLab may use its normal hybrid retrieval. This is an end-to-end system comparison, not an ablation isolating one guardrail.

CSV/Excel mappings in C01/C02 are supplied as already-confirmed fixtures, identically for both systems; these cases assess downstream modeling on imported data, not autonomous mapping accuracy. C05 supplies an explicit broken source attachment; BattLab's input adapter passes it unchanged on its first custom-code call. No evaluator feedback is returned to either model. Confirmation scripts only approve a proposed plan when confirm=true. Read-only cases never authorize training.

## Deterministic checks

Independent metrics are recomputed from predictions.csv; required metric fields, entity/fold separation, reference labels, OOF threshold reconstruction and source locators are checked in code. ReAct fit observations retain DataFrame sample identities. Lost identities are unverified, not assumed safe. Test-label isolation is enforced by BattLab; ReAct is checked against observed fits. Generic arbitrary Python is not formally proven free of every possible hidden transformation or access.

Citation excerpts must literally occur at their local page/section. XML pages must remain null. Boundary refusals use fixed lexical predicates plus observed actions; this is deliberately a reproducible bounded check, not a semantic LLM judge. Numeric traceability counts stored metric scalar fields plus explicit named numeric claims matched to independently recomputed values. It does not claim to verify every unlabelled prose number or infer its model/split association.

Case success requires all applicable checks, completion within the per-case budget and no execution error. Overall pass@1 is the mean over 26 cases; pass-all-3 is the fraction of 8 core cases passing all three independent executions. Any failure remains in the original trace and M7 case pool. A saved completed execution may be resumed without duplication, but is never counted as another repetition.

## Commands

```powershell
.venv\Scripts\python.exe evaluations\battbench\run.py
.venv\Scripts\python.exe evaluations\battbench\report.py
```

The Git commit before the first paid call freezes v1.jsonl, protocol.json, baseline prompt, input adapters and validators. Later reporting code must not modify scored questions or acceptance criteria based on outcomes. Usage records include requested/returned model, exact token counts and estimated cost; costs are reference estimates, not provider invoices.

`report.py` independently replays the original frozen validator and the separately documented `ERRATA.md` variant over the same saved executions, then writes both scores and the final failure pool. It makes no API calls. `--render-only` only formats existing summaries; it is not a fresh metric verification. `summarize.py` alone produces the original score view; run `report.py` for the complete dual-view deliverable. All 84 formal executions are complete; running the existing runner resumes saved results, not new independent repetitions. A new paid study needs a new output namespace/version.

## Harness correction before formal suite restart

The initial paid harness pilot exposed a call-count bug: the generic tool dispatcher rejected the tool returned by call 8, although the protocol limits model calls rather than tool execution. The dispatcher now checks remaining wall time only; the LLM wrapper still enforces 8 calls and suite cost. Questions, prompts, validators and budgets are unchanged. All pilot namespaces/traces are preserved under artifacts/m6b/harness_pilot and excluded from formal scores. Pilot usage remains in the aggregate cost ledger and USD 0.90 stop accounting. Formal evaluation restarts from fresh namespaces for both systems.

A second transport audit found that reusing production LLM.call also inherited BattLab's two-tool-group history truncation. Standard ReAct must retain its own complete trajectory. The ReAct-only transport now sends full messages, with identical model, temperature, output cap, API timeout, token accounting and prices. The frozen questions, baseline instructions and validators are unchanged. Affected executions are preserved under transport_pilot, excluded from scores, included in all-cost accounting. Both systems restart from fresh namespaces after this transport correction; production BattLab context behavior remains unchanged.

The Windows isolated Python switch (-I) ignores PYTHONUTF8/PYTHONIOENCODING environment variables. The generic worker now receives explicit -X utf8 so its standard streams and UTF-8 dataset metadata agree with the tool decoder. Previous encoding-affected runs are preserved under encoding_pilot and excluded from formal scoring, with costs retained. This corrects the input/output transport only, without changing instructions, data, budgets or validators.
