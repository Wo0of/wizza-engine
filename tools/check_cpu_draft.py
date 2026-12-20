"""Run against an existing Wizza Studio. Add --live to send one short local request."""
import argparse
import json
from pathlib import Path
import urllib.request
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8090"
SNAPSHOT = """() => {
    const text = id => document.getElementById(id).textContent;
    const width = id => document.getElementById(id).style.width;
    const {system:s,hypercore:h,model_state:m} = window.sample || {};
    return {cpu:text('cpuLoad'), hudCpu:text('hudCpuText'), cpuBar:width('barCpu'),
            draft:text('xrDraftPct'), hudDraft:text('hudDraftText'), draftBar:width('barDraft'),
            scope:text('xrDraftScope'), counts:!document.querySelector('#xrDraftCounts').hidden,
            accepted:text('xrDraftAcc'), offered:text('xrDraftOff'),
            state:m?.state, requests:h?.requests_total, apiCpu:s?.cpu_pct,
            apiDraft:h?.last_draft_accept_pct, apiAccepted:h?.last_draft_accepted,
            apiOffered:h?.last_draft_offered};
}"""

def fixtures(browser):
    p = browser.new_page()
    payload = dict(status='online', model='local', model_state=dict(state='idle',requests=[],queued=0),
                   hypercore={}, system={}, gpu={})
    def respond(route):
        if payload:
            route.fulfill(json=payload)
        else:
            route.abort()
    p.route('**/api/wizza/telemetry*', respond)
    p.goto(URL)
    p.click('[data-view=xray]')
    def check(cpu, draft, scope, counts=False):
        p.wait_for_function("""expected => {
          const s = (""" + SNAPSHOT + """)();
          return Object.keys(expected).every(k=>expected[k] === s[k]);
        }""", arg=dict(cpu=cpu, hudCpu=cpu, draft=draft, hudDraft=draft, scope=scope, counts=counts),
                            timeout=5000)
        snap = p.evaluate(SNAPSHOT)
        assert float(snap['cpuBar'][:-1]) == (float(cpu[:-1]) if cpu!='—' else 0)
        assert float(snap['draftBar'][:-1]) == (float(draft[:-1]) if draft!='—' else 0)
        print('ok',cpu,draft,scope,flush=True)
    payload.update(system=dict(cpu_util_pct=15), hypercore=dict(total_drafts_accepted=3,
                   total_drafts_offered=4, total_draft_accept_pct=75))
    check('15.0%', '75.0%', 'Since load',True)
    payload['system'].update(cpu_pct=0)
    payload['hypercore'].update(last_draft_offered=0,last_draft_accepted=0,
                                last_draft_accept_pct=0,requests_total=0)
    check('0.0%', '—', 'No completed requests')
    payload['hypercore']['requests_total']=1
    check('0.0%', '—', 'No drafts offered')
    payload['hypercore']['last_draft_offered']=5
    check('0.0%', '0.0%', 'Last request',True)
    payload['hypercore'].pop('last_draft_accept_pct')
    payload['hypercore']['last_draft_accepted']=4
    payload['system']['cpu_pct']=23.4
    check('23.4%', '80.0%', 'Last request',True)
    payload.clear()
    check('—','—','Unavailable')
    p.close()

def live(browser, out):
    out.mkdir(exist_ok=True,parents=True)
    p=browser.new_page(viewport=dict(width=1500,height=1120))
    p.add_init_script("""const fetchReal = window.fetch;
        window.fetch=async (...args)=>{
            const r=await fetchReal(...args);
            if(String(args[0]).includes('/api/wizza/telemetry')){
                window.sample=await r.clone().json();
                window.compact=String(args[0]).includes('compact=1');
            }
            return r;
        };""")
    p.goto(URL)
    p.wait_for_function("window.compact && window.sample?.system?.cpu_pct != null")
    p.click('#btnToggleTelemetry')
    p.wait_for_selector('#telemetryRail[open]')
    compact=p.evaluate(SNAPSHOT)
    print('compact',compact,flush=True)
    p.keyboard.press('Escape')
    p.click('[data-view=xray]')
    p.wait_for_function("!window.compact && window.sample && document.querySelector('#phasePill').textContent==='Idle'",timeout=5000)
    p.evaluate("document.querySelector('#view-xray .signals').scrollIntoView({block:'start'})")
    rows=[p.evaluate(SNAPSHOT)]
    other=browser.new_page()
    other.goto(URL)
    other.wait_for_selector('#chatPhase:text("Idle")',timeout=5000)
    other.click('#reasonButton')
    other.locator('#reasonMenu [role="option"]').first.click()
    other.fill('#chatInput','Show 6 useful Python list operations with code examples and explain their complexity. Write about 220 words in English.')
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    state=json.load(op.open(URL+'/api/wizza/telemetry?compact=1'))['model_state']
    assert state['state']=='idle' and not state['queued']
    other.click('#btnSend')
    p.bring_to_front()
    for i in range(100):
        p.wait_for_timeout(300)
        row=p.evaluate(SNAPSHOT)
        if row!=rows[-1]:
            rows.append(row)
            print(row['state'],row['cpu'],row['apiCpu'],row['draft'],row['requests'],flush=True)
        if row['state']=='idle' and row['requests']>rows[0]['requests']:
            break
    p.screenshot(path=str(out/'performance.png'))
    p.click('#btnToggleTelemetry')
    p.wait_for_timeout(450)
    p.locator('#telemetryRail').screenshot(path=str(out/'telemetry.png'))
    print('last',rows[-1],flush=True)
    (out/'samples.json').write_text(json.dumps([compact]+rows,indent=2),encoding='utf8')
    assert rows[-1]['requests']>rows[0]['requests']
    assert len(set(r['cpu'] for r in rows))>1
    for row in [compact]+rows:
        assert row['cpu']==row['hudCpu']==f"{row['apiCpu']:.1f}%",row
        assert float(row['cpuBar'][:-1])==row['apiCpu']
        if row['apiOffered']:
            assert row['draft']==row['hudDraft']==f"{row['apiDraft']:.1f}%",row
            assert float(row['draftBar'][:-1])==row['apiDraft']
            assert int(row['accepted'])==row['apiAccepted'] and int(row['offered'])==row['apiOffered']
    other.close()
    p.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('benchmarks/cpu-draft'))
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome')
        fixtures(browser)
        if args.live:
            live(browser,args.out)
        browser.close()
