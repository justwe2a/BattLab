export function routerLabel(system:any) {
  if (system.router_status==="ready") return "本地路由 CPU 就绪";
  if (!system.capabilities?.router) return "CPU 路由未安装";
  if (system.router_status==="loading") return "CPU 路由加载中…";
  return system.router_status==="unavailable" ? "CPU 路由加载失败" : "CPU 路由未加载";
}

export default function SystemOverview({system,close}:{system:any;close:()=>void}){
  const usage=system?.usage;
  const caps=system?.capabilities;
  return <div className="overview-shade" onClick={close}>
    <section className="overview-card" role="dialog" aria-label="费用与系统概览" onClick={e=>e.stopPropagation()}>
      <button className="overview-close" onClick={close}>关闭</button>
      <h2>费用与系统概览</h2>
      {!usage ? <p>{system?.connectionFailed?"连接失败，请检查工作台服务。":"正在读取服务状态…"}</p> : <>
        <dl>
          <dt>DeepSeek 累计调用</dt><dd>{usage.calls} 次</dd>
          <dt>输入 / 输出 token</dt><dd>{usage.input_tokens} / {usage.output_tokens}</dd>
          <dt>估算费用</dt><dd>USD {Number(usage.estimated_usd).toFixed(6)}</dd>
          <dt>本地路由</dt><dd>{routerLabel(system)}</dd>
          <dt>Qdrant</dt><dd>{system.qdrant_online?"在线":"未连接"}</dd>
          <dt>GPU 检索</dt><dd>{!caps?.retrieval?"未安装模型或依赖":({loading:"加载中",ready:"就绪",unavailable:"加载失败"} as Record<string,string>)[system.models_state]||"未加载"}</dd>
          <dt>本地知识库</dt><dd>{system.terms} 条术语 / {system.documents} 份文献</dd>
          <dt>机理审核</dt><dd>{system.approved_mechanisms} 已审核 / {system.needs_edit_mechanisms} 待修改 / {system.draft_mechanisms} 草稿</dd>
          <dt>可选依赖</dt><dd>SHAP {caps?.shap?"已安装":"未安装"} · PyTorch {caps?.torch?"已安装":"未安装"}</dd>
        </dl>
        {(!caps?.router||!caps?.retrieval||!system.terms||!caps?.shap) &&
          <p>样例和表格基线可离线运行。路由权重、检索模型与高级分析依赖可按项目内 docs/environment/PUBLIC_SETUP.md 配置。</p>}
        <p>{usage.note}</p>
      </>}
    </section>
  </div>;
}
