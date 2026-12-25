import { useEffect, useRef, useState } from 'react'
import { StatCard, Div, ProgressBar, FlipCard, BarChart } from './UI'

// Customer Care tab for the Churn page. Live feed polls the care API (SQLite-backed, simulated contacts).
const IC: Record<string,string> = {
  billing_dispute:'#ff4757', cancel_service:'#ff4757', competitor_offer:'#f5a623', billing_question:'#4f8ef7',
  outage_report:'#06c8d4', slow_speed:'#06c8d4', technical_help:'#9ab0d0', plan_change:'#00d68f',
}
const LBL: Record<string,string> = {
  billing_dispute:'Billing dispute', cancel_service:'Wants to cancel', competitor_offer:'Competitor offer', billing_question:'Billing question',
  outage_report:'Outage report', slow_speed:'Slow speed', technical_help:'Technical help', plan_change:'Plan change',
}
const TIER: Record<string,string> = { high:'var(--red)', elevated:'var(--amber)', low:'var(--green)' }
const pct = (x:number)=> `${Math.round(x*100)}%`
const EXAMPLES = [
  'I was charged twice and I want my money back',
  'Vodafone offered me a cheaper deal, can you match it?',
  'My internet is very slow every evening',
  'Please cancel my contract, I have had enough',
  'How do I change my wifi password?',
]

function Badge({ intent }: { intent: string }) {
  const c = IC[intent] || '#9ab0d0'
  return <span style={{ fontSize:10, fontWeight:700, padding:'2px 8px', borderRadius:20, color:c, border:`1px solid ${c}55`, background:`${c}18`, whiteSpace:'nowrap' }}>{LBL[intent]||intent}</span>
}

function RiskMove({ a, b }: { a:number, b:number }) {
  const d = b - a
  const col = d > 0.005 ? 'var(--red)' : d < -0.005 ? 'var(--green)' : 'var(--muted, #9ab0d0)'
  return <span style={{ fontFamily:'JetBrains Mono, monospace', fontSize:12 }}>{pct(a)} → <b style={{ color:col }}>{pct(b)}</b> {d > 0.005 ? '▲' : d < -0.005 ? '▼' : ''}</span>
}

export default function CareTab({ api }: { api: string }) {
  const [sum, setSum] = useState<any>(null)
  const [feed, setFeed] = useState<any[]>([])
  const [intents, setIntents] = useState<any>(null)
  const [err, setErr] = useState(false)
  const [paused, setPaused] = useState(false)
  const [txt, setTxt] = useState(EXAMPLES[1])
  const [cid, setCid] = useState('CUS-0023')
  const [res, setRes] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [sel, setSel] = useState<string>('')
  const [cust, setCust] = useState<any>(null)
  const [list, setList] = useState<any[]>([])
  const pausedRef = useRef(false); pausedRef.current = paused

  useEffect(() => {
    const load = async () => {
      if (pausedRef.current) return
      try {
        const [s, f] = await Promise.all([fetch(`${api}/api/care/summary`), fetch(`${api}/api/care/feed?limit=14`)])
        if (!s.ok || !f.ok) throw new Error()
        setSum(await s.json()); setFeed(await f.json()); setErr(false)
      } catch { setErr(true) }
    }
    load(); const t = setInterval(load, 2000); return () => clearInterval(t)
  }, [api])

  useEffect(() => {
    fetch(`${api}/api/care/intents`).then(r => r.ok ? r.json() : null).then(setIntents).catch(() => {})
    fetch(`${api}/api/care/customers`).then(r => r.ok ? r.json() : null).then(d => { if (d) { setList(d); if (d[0]) setSel(d[0].customer_id) } }).catch(() => {})
  }, [api])

  useEffect(() => {
    if (!sel) return
    fetch(`${api}/api/care/customer/${sel}`).then(r => r.ok ? r.json() : null).then(setCust).catch(() => {})
  }, [api, sel, sum?.contacts_live])

  const classify = async () => {
    setBusy(true)
    try {
      const r = await fetch(`${api}/api/care/classify`, { method:'POST', headers:{ 'Content-Type':'application/json' }, body: JSON.stringify({ text: txt, customer_id: cid || null }) })
      setRes(r.ok ? await r.json() : { error: `API ${r.status}` })
    } catch { setRes({ error: 'API not reachable' }) }
    setBusy(false)
  }

  if (err && !sum) return (
    <div className="card" style={{ padding:24 }}>
      <b>Customer-care API not reachable.</b>
      <div style={{ color:'var(--muted,#9ab0d0)', fontSize:13, marginTop:6 }}>Start the API (it also starts the live contact simulator) and make sure VITE_API points to it.</div>
    </div>
  )
  if (!sum) return <div className="card" style={{ padding:24 }}>Loading customer-care stream…</div>

  const seg = sum.segments || {}
  const mix = intents?.mix
  const cv = intents?.cv?.[intents?.best]
  const cnt = intents?.counts || {}
  const top = Object.entries(cnt).sort((a:any,b:any)=>b[1]-a[1]).map(([k,v]:any)=>({ label: LBL[k]||k, value: v as number }))

  return (
    <div style={{ display:'flex', flexDirection:'column', gap:18 }}>
      <div style={{ display:'flex', gap:10, alignItems:'center', fontSize:12, color:'var(--muted,#9ab0d0)' }}>
        <span style={{ color: err ? 'var(--red)' : 'var(--green)' }}>● {err ? 'reconnecting' : 'live'}</span>
        <span>simulated data · sim clock {String(sum.sim_time).slice(0,16).replace('T',' ')} · 1 real second ≈ 1 simulated hour</span>
        <button className="btn" style={{ marginLeft:'auto' }} onClick={()=>setPaused(p=>!p)}>{paused ? '▶ Resume' : '⏸ Pause'}</button>
      </div>

      <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(170px,1fr))', gap:12 }}>
        <StatCard icon="📞" label="Contacts, last 30 d" value={sum.contacts_30d} sub={`${sum.contacts_live} new since start`} color="var(--cyan)" />
        <StatCard icon="🧾" label="Disputes, 30 d" value={sum.disputes_30d} sub={`${sum.open_disputes_now} unresolved`} color="var(--red)" />
        <StatCard icon="🚪" label="Cancel / competitor, 30 d" value={sum.churn_intent_30d} sub="intent from text" color="var(--amber)" />
        <StatCard icon="🔁" label="Repeat callers (3+ in 30 d)" value={sum.repeat_callers} sub="customers" color="var(--cyan)" />
        <StatCard icon="🚨" label="High-risk customers" value={sum.tiers.high} sub={`${sum.tiers.elevated} elevated · ${sum.tiers.low} low`} color="var(--red)" />
      </div>

      <div style={{ display:'grid', gridTemplateColumns:'minmax(0,1.5fr) minmax(0,1fr)', gap:18 }}>
        <div className="card" style={{ padding:16 }}>
          <Div label="LIVE CONTACT FEED" right="intent · churn risk before → after" />
          <div style={{ display:'flex', flexDirection:'column', gap:8, maxHeight:430, overflow:'auto' }}>
            {feed.length === 0 && <div style={{ fontSize:13, color:'var(--muted,#9ab0d0)' }}>Waiting for the first live contact…</div>}
            {feed.map(c => (
              <div key={c.contact_id} onClick={()=>setSel(c.customer_id)} style={{ cursor:'pointer', padding:'9px 11px', borderRadius:10, background:'var(--s2)', borderLeft:`3px solid ${TIER[c.tier]}` }}>
                <div style={{ display:'flex', gap:8, alignItems:'center', flexWrap:'wrap' }}>
                  <b style={{ fontSize:12 }}>{c.customer_id}</b>
                  <span style={{ fontSize:10, color:'var(--muted,#9ab0d0)' }}>{c.plan_type} · {c.channel}</span>
                  <Badge intent={c.intent} />
                  <span style={{ fontSize:10, color:'var(--muted,#9ab0d0)' }}>{c.resolved ? 'resolved' : 'open'} · conf {pct(c.confidence)}</span>
                  <span style={{ marginLeft:'auto' }}><RiskMove a={c.risk_before} b={c.risk_after} /></span>
                </div>
                <div style={{ fontSize:12.5, marginTop:5, opacity:.9 }}>“{c.text}”</div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ display:'flex', flexDirection:'column', gap:18 }}>
          <div className="card" style={{ padding:16 }}>
            <Div label="TRY IT · INTENT + CHURN EFFECT" />
            <textarea value={txt} onChange={e=>setTxt(e.target.value)} rows={3}
              style={{ width:'100%', background:'var(--s2)', color:'var(--text)', border:'1px solid var(--border)', borderRadius:8, padding:10, fontSize:13, resize:'vertical' }} />
            <div style={{ display:'flex', gap:6, flexWrap:'wrap', margin:'8px 0' }}>
              {EXAMPLES.map(e => <button key={e} className="btn" style={{ fontSize:10 }} onClick={()=>setTxt(e)}>{e.length > 28 ? e.slice(0,28)+'…' : e}</button>)}
            </div>
            <div style={{ display:'flex', gap:8, alignItems:'center' }}>
              <input value={cid} onChange={e=>setCid(e.target.value)} placeholder="customer id (optional)"
                style={{ flex:1, background:'var(--s2)', color:'var(--text)', border:'1px solid var(--border)', borderRadius:8, padding:'7px 10px', fontSize:12 }} />
              <button className="btn btn-primary" disabled={busy || !txt.trim()} onClick={classify}>{busy ? '…' : 'Classify'}</button>
            </div>
            {res?.error && <div style={{ color:'var(--red)', fontSize:12, marginTop:8 }}>{res.error}</div>}
            {res && !res.error && (
              <div style={{ marginTop:12 }}>
                <div style={{ display:'flex', gap:8, alignItems:'center' }}><Badge intent={res.intent} /><span style={{ fontSize:12 }}>confidence {pct(res.confidence)} · sentiment {res.sentiment}</span></div>
                <div style={{ marginTop:8, display:'flex', flexDirection:'column', gap:3 }}>
                  {Object.entries(res.probs as Record<string,number>).sort((a,b)=>b[1]-a[1]).slice(0,4).map(([k,v]) => (
                    <div key={k} style={{ display:'flex', gap:8, alignItems:'center', fontSize:11 }}><span style={{ width:110 }}>{LBL[k]}</span><div style={{ flex:1 }}><ProgressBar value={v*100} color={IC[k]} /></div><span style={{ width:34, textAlign:'right' }}>{pct(v)}</span></div>
                  ))}
                </div>
                {res.what_if && <div style={{ marginTop:10, fontSize:13 }}>If {res.customer_id} sent this (unresolved): churn risk <RiskMove a={res.risk_before} b={res.risk_after} /> <span style={{ color: TIER[res.tier] }}>({res.tier})</span></div>}
              </div>
            )}
          </div>

          <div className="card" style={{ padding:16 }}>
            <Div label="PREPAID VS POSTPAID" right="simulated plan type" />
            <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:10 }}>
              {['Prepaid','Postpaid'].map(p => seg[p] && (
                <FlipCard key={p} height={150} front={
                  <div style={{ padding:12 }}>
                    <div style={{ fontSize:11, color:'var(--muted,#9ab0d0)' }}>{p} · {seg[p].customers} customers</div>
                    <div style={{ fontSize:28, fontWeight:800, color: seg[p].avg_risk > .4 ? 'var(--red)' : 'var(--green)' }}>{pct(seg[p].avg_risk)}</div>
                    <div style={{ fontSize:11 }}>average churn risk</div>
                    <div style={{ fontSize:11, marginTop:6 }}>click for details</div>
                  </div>} back={
                  <div style={{ padding:12, fontSize:12, lineHeight:1.7 }}>
                    <b>{p}</b><br />churn rate {pct(seg[p].churn_rate)}<br />calls / 90 d {seg[p].avg_calls_90d.toFixed(1)}<br />customers with a dispute {pct(seg[p].dispute_rate)}
                  </div>} />
              ))}
            </div>
          </div>
        </div>
      </div>

      <div style={{ display:'grid', gridTemplateColumns:'minmax(0,1fr) minmax(0,1fr)', gap:18 }}>
        <div className="card" style={{ padding:16 }}>
          <Div label="CUSTOMER TIMELINE" right="click a feed row, or pick" />
          <select value={sel} onChange={e=>setSel(e.target.value)} style={{ background:'var(--s2)', color:'var(--text)', border:'1px solid var(--border)', borderRadius:8, padding:'6px 10px', marginBottom:10 }}>
            {list.map(l => <option key={l.customer_id} value={l.customer_id}>{l.customer_id} · {l.plan_type} · {l.calls} calls</option>)}
            {sel && !list.find(l => l.customer_id === sel) && <option value={sel}>{sel}</option>}
          </select>
          {cust && (<>
            <div style={{ display:'flex', gap:14, flexWrap:'wrap', fontSize:12, marginBottom:10 }}>
              <span>risk <b style={{ color: TIER[cust.tier] }}>{pct(cust.risk)} ({cust.tier})</b></span>
              <span>{cust.plan_type}</span><span>{cust.contract_type}</span><span>tenure {Math.round(cust.tenure_months)} mo</span>
              <span>calls 30/90 d: {cust.features.care_calls_30d}/{cust.features.care_calls_90d}</span>
              <span>disputes {cust.features.dispute_count_90d} ({cust.features.open_disputes} open)</span>
              <span>cancel/competitor {cust.features.cancel_intent_90d}/{cust.features.competitor_intent_90d}</span>
            </div>
            <div style={{ maxHeight:280, overflow:'auto', display:'flex', flexDirection:'column', gap:6 }}>
              {cust.timeline.map((t:any,i:number) => (
                <div key={i} style={{ fontSize:12, padding:'6px 9px', background:'var(--s2)', borderRadius:8 }}>
                  <span style={{ color:'var(--muted,#9ab0d0)', marginRight:8 }}>{String(t.ts).slice(0,10)}</span><Badge intent={t.intent} /> <span style={{ opacity:.85 }}>{t.channel} · {t.resolved ? 'resolved' : 'open'}</span>
                  <div style={{ marginTop:3, opacity:.85 }}>“{t.text}”</div>
                </div>
              ))}
            </div>
          </>)}
        </div>

        <div className="card" style={{ padding:16 }}>
          <Div label="DOES IT HELP? (CROSS-VALIDATED)" right="simulated data" />
          {cv && (<>
            <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:10, marginBottom:10 }}>
              <StatCard icon="📉" label="AUC without care" value={cv.auc_base.toFixed(3)} sub={`±${cv.auc_base_sd.toFixed(3)}`} color="var(--muted,#9ab0d0)" />
              <StatCard icon="📈" label="AUC with care" value={cv.auc_care.toFixed(3)} sub={`better in ${cv.folds_better}/${cv.folds} folds`} color="var(--green)" />
            </div>
            <div style={{ fontSize:12, lineHeight:1.6 }}>
              Intent model: {pct(intents.classifier.holdout_accuracy)} on held-out generated text, {pct(intents.classifier.handwritten_accuracy)} on {intents.classifier.handwritten_n} fresh hand-written messages.
              <br /><b>Read this with care:</b> calls, disputes and intents are simulated to correlate with churn, so the gain shows the pipeline works, not what real customers would give.
            </div>
          </>)}
          <div style={{ marginTop:12 }}><Div label="INTENTS SEEN SO FAR" /></div>
          <BarChart data={top} color="#06c8d4" h={70} />
          {mix && <div style={{ fontSize:11, marginTop:8, color:'var(--muted,#9ab0d0)' }}>
            Churners: {pct(mix.churners.billing_dispute)} disputes, {pct(mix.churners.cancel_service + mix.churners.competitor_offer)} cancel/competitor · Stayers: {pct(mix.stayers.billing_dispute)}, {pct(mix.stayers.cancel_service + mix.stayers.competitor_offer)}
          </div>}
        </div>
      </div>
    </div>
  )
}
