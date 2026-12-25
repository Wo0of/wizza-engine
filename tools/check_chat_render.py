"""Regression tests for Studio. Real UI + deterministic streaming fixture, no inference."""
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
q=root/'benchmarks/chat-20261218'
q.mkdir(exist_ok=True,parents=True)
url='http://127.0.0.1:8090'
with sync_playwright() as w:
    browser=w.chromium.launch(channel="chrome")
    p=browser.new_page(viewport=dict(width=1440,height=900))
    p.set_default_timeout(5000)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.add_init_script("""(()=>{
      const net=window.fetch;
      window.fetch=(input,opts={})=>{
        if(!String(input).endsWith("/chat/completions"))return net(input,opts);
        const enc=new TextEncoder();
        return Promise.resolve(new Response(new ReadableStream({
          start(controller){
            opts.signal.addEventListener('abort',()=>controller.error(new DOMException('Stopped','AbortError')));
            window.emit=delta=>controller.enqueue(enc.encode("data: "+JSON.stringify({choices:[{delta}]})+"\\n\\n"));
            window.finish=()=>{controller.enqueue(enc.encode("data: [DONE]\\n\\n"));controller.close()};
          }}),{headers:{"Content-Type":"text/event-stream"}}));
      };
      Object.defineProperty(navigator,"clipboard",{value:{writeText:s=>{window.testCopy=s;return Promise.resolve()}}});
    })()""")
    live=dict(state="idle",queued=0,gen=1,requests=[])
    payload=dict(status="online",model="local",model_state=live,max_context=262144,hypercore={},gpu={},system={})
    p.route("**/api/wizza/telemetry*",lambda route:route.fulfill(json=payload))
    p.emulate_media(reduced_motion="no-preference")
    p.goto(url)
    def wait(s):
        try:p.wait_for_function(s)
        except Exception:
            print("WAIT FAILED",s,errors,p.inner_text('#view-chat')[:550]);raise
    wait("chatPhase.innerText==='Idle'")
    assert p.locator('#motion').count()==0 and not p.is_visible("#btnStopGen")
    assert p.evaluate("document.fonts.check('14px Inter')")
    frame = "() => document.querySelector('#pixelSky').toDataURL()"
    def expect_motion(active):
        image = p.evaluate(frame)
        if active:
            p.wait_for_function("before => document.querySelector('#pixelSky').toDataURL() !== before", arg=image)
        else:
            p.wait_for_timeout(300)
            assert p.evaluate(frame) == image
    expect_motion(True)
    p.click('#modelStateButton')
    p.click('#openPerformance')
    p.wait_for_selector('#view-xray.active')
    expect_motion(False)
    p.click('.nav-tab[data-view=chat]')
    p.click('.controls [data-settings]')
    p.wait_for_selector('#settings[open]')
    assert p.locator('#animateLogo').count() == 0
    p.click('#settings .done')
    p.click('.starter-card:last-child')
    assert p.input_value('#chatInput').startswith("Summarize")
    p.fill("#chatInput","Show me a TypeScript example and a quick comparison.")
    p.click("#btnSend")
    wait("typeof window.emit==='function'")
    def emit(text):
        p.evaluate("text=>window.emit({content:text})",text)
        p.wait_for_timeout(80)
    live.update(state='reading',prompt_read=74,prompt_total=1500,reused=0,prefill_tok_s_mean=1214)
    wait("chatPhase.innerText==='Prefill'")
    live.update(state="generating",phase="answering",generated=74,tok_s=120.3)
    p.evaluate("emit({reasoning_content:'Planning the example'})")
    wait("chatPhase.innerText==='Thinking'")
    emit("## Simple types\n\nA **typed")
    wait("Boolean(document.querySelector('.streaming strong'))")
    emit(" function** uses `a < b`.\n\n``")
    emit("`typescript\nfunction add(a: number, b: number) {\n  return a + b;")
    wait("Boolean(document.querySelector('.streaming .hljs-keyword')) && chatPhase.innerText==='Answering'")
    assert p.inner_text(".inline-code")=="a < b"
    assert p.is_visible("#btnStopGen") and not p.is_visible("#btnSend")
    p.evaluate("window.savedNode=document.querySelector('.streaming h2')")
    emit("\n}\nconsole.log(add(2, 3));\n``")
    assert '`' not in p.inner_text('pre code')
    emit("`\n\n| Input | Result |\n| --- | --- |\n| 2 + 3 | 5 |\n")
    wait("Boolean(document.querySelector('.streaming td')) && window.savedNode.isConnected")
    p.click('.copy-code-btn')
    assert p.evaluate('window.testCopy')=='function add(a: number, b: number) {\n  return a + b;\n}\nconsole.log(add(2, 3));'
    p.screenshot(path=str(q/'stream-fixture.png'))

    emit("\n\n**Quadratic formula**\n\n" + r"For $ax^2 + bx + c = 0$ with \(a \ne 0\), the roots are")
    emit("\n\\[\n" + r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}")
    emit("{2a}\n\\]\n\n")
    wait("document.querySelectorAll('.streaming .katex').length===3")
    emit("$$\\int_0^1 x^2\\,dx=\\frac{1}{3}$$\n\n")
    emit("~~~math\n\\sum_{i=1}^n i=\\frac{n(n+1)}{2}\n~~~\n")
    wait("document.querySelectorAll('.streaming .katex-display').length===3")
    p.evaluate("document.fonts.ready")
    assert p.evaluate("Array.from(document.fonts).some(f=>f.family.includes('KaTeX_Main')&&f.status==='loaded')")
    p.locator('.assistant .msg-body').screenshot(path=str(q/'math.png'))
    p.set_viewport_size(dict(width=390,height=844))
    if p.evaluate("document.documentElement.classList.contains('dark')"):
        p.evaluate("document.getElementById('theme').click()")
    p.locator('.assistant .msg-body').screenshot(path=str(q/'math-light.png'))
    assert p.evaluate("chatScroll.scrollWidth<=chatScroll.clientWidth+1")
    assert p.evaluate("""() => {
        const div=document.createElement('div')
        div.style.width='210px'
        div.innerHTML=WizzaRender.html('$$'+'x^2+'.repeat(30)+'1$$')
        document.body.append(div)
        const b=div.firstElementChild
        const fits=b.scrollWidth>b.clientWidth&&div.scrollWidth<=210
        div.remove()
        return fits
    }""")
    p.set_viewport_size(dict(width=1440,height=900))
    p.evaluate("document.getElementById('theme').click()")
    def mathcheck(s,count):
        result=p.evaluate("""s=>{
          const el=document.createElement('div')
          el.innerHTML=WizzaRender.html(s)
          return [el.querySelectorAll('.katex').length,el.querySelectorAll('a,img,script,iframe,[onclick],[onerror]').length,el.textContent.slice(0,160)]
        }""",s)
        assert result[:2]==[count,0], (s,result)
    mathcheck("Price $5 and $10, "+chr(96)+"$x$"+chr(96)+r" and \$5",0)
    mathcheck(r"\boxed{\frac{1}{2}}",1)
    mathcheck("~~~python\ns = '$x$'\n~~~",0)
    mathcheck(r"$\frac{a}{$",0)
    mathcheck(r"สมการ \(a_b+c^2\) กับ $x \leq 2$ และ $t_2$",3)
    mathcheck(r"\begin{align*}a&=b\\c&=d\end{align*}",1)
    mathcheck(r"$$\href{javascript:alert(1)}{x}$$",1)
    mathcheck(r"$\includegraphics{https://example.org/x}$",1)
    mathcheck(r"\[ \begin{pmatrix}a&b\\c&d\end{pmatrix} \]",1)
    mathcheck(r"**Result** $x^2$ and $y^2$.",2)

    emit('\n<img src=x onerror="window.unsafe=true">\n\n[bad](javascript:alert(2))')
    p.evaluate("finish()")
    wait("!document.querySelector('.streaming')")
    assert not p.locator(".assistant .msg-body img,.assistant .msg-body a").count()
    assert p.locator('.assistant .hljs-keyword').count() and not p.evaluate('window.unsafe')
    live.update(state='idle',phase=None,tok_s=None)
    p.reload()
    wait("Boolean(document.querySelector('.assistant .hljs-keyword'))")
    assert p.inner_text('.inline-code')=='a < b'
    assert p.locator('.assistant .katex').count()==5
    p.fill('#chatInput','Start writing code.')
    p.click('#btnSend')
    wait("typeof window.emit==='function'")
    emit("```python\nprint('hello')")
    p.click('#btnStopGen')
    wait("document.querySelector('.assistant:last-child .msg-metrics').innerText.includes('Stopped after')")
    assert p.inner_text('.assistant:last-child code')=="print('hello')"
    p.click('#btnNewChat')
    wait("!document.querySelector('#motion') && !document.querySelector('.streaming')")
    for width,height in [(1440,900),(1200,750),(1024,768),(860,648),(768,1024),(390,844),(320,568),(844,390)]:
        p.set_viewport_size(dict(width=width,height=height))
        p.wait_for_timeout(80)
        assert p.evaluate("""() => ['header','#view-chat','.dock','.controls','.starters'].every(sel=>{
            let el=document.querySelector(sel);return el.scrollWidth<=el.clientWidth+1})"""), width
        p.click("#modelStateButton")
        pos=p.locator('#chatModelState').bounding_box()
        assert 0<=pos['x'] and pos['x']+pos['width']<=width+1, (width,pos)
        p.keyboard.press('Escape')
    p.set_viewport_size(dict(width=1440,height=900))
    p.click('#theme')
    expect_motion(True)
    p.emulate_media(reduced_motion="reduce")
    p.wait_for_timeout(120)
    expect_motion(False)
    p.emulate_media(reduced_motion="no-preference")
    expect_motion(True)
    assert p.locator('#animateLogo').count() == 0
    assert not errors, errors
    print("PASS: math, state, performance link, automatic logo motion and pause, 8 viewports, emphasis, inline, split fences, highlighting, copy, table, markup safety, reload, stop")
    browser.close()
