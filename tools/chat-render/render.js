import {Marked,Lexer} from "marked";
import DOMPurify from "dompurify";

const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const alias = new Map(Object.entries({jsx:"javascript",tsx:"typescript",vue:"xml",html:"xml","c++":"cpp","c#":"csharp",zsh:"bash",sh:"bash",ps1:"powershell",cuda:"cpp",jsonc:"json"}));
function languageName(info, text) {
  const lang = info?.trim().split(/\s+/)[0]?.toLowerCase() || "";
  if (lang) return alias.get(lang) || lang;
  if (/^\s*(?:def |from \w+ import |import \w+\s*$|class \w+.*:|print\()/m.test(text)) return "python";
  if (/^\s*(?:const |let |function |console\.log\()/m.test(text)) return "javascript";
  if (/^\s*[{[]\s*"/.test(text)) return "json";
  if (/^\s*<\w+[^>]*>/.test(text)) return "xml";
  return "code";
}
const parser=new Marked({gfm:true,breaks:true,async:false,renderer:{
  html({text}) { return escape(text); },
  image({text}) { return escape(text); },
  link({href,tokens}) {
    const label=this.parser.parseInline(tokens);
    return /^https?:\/\//i.test(href) ? '<a target="_blank" rel="noopener noreferrer" href="'+escape(href)+'">'+label+'</a>' : label;
  },
  codespan({text}) { return '<code class="inline-code">'+escape(text)+'</code>'; },
  code({text,lang}) {
    const language=languageName(lang,text);
    let src=escape(text);
    if (text.length < 180000 && hljs.getLanguage(language)) {
      try {src=hljs.highlight(text,{language,ignoreIllegals:true}).value;} catch {}
    }
    return '<div class="code-block-wrap"><div class="code-block-bar"><span>'+escape((lang?.split(/\s+/)[0]||language).slice(0,28))+
      '</span><button type="button" class="copy-code-btn">Copy code</button></div><pre><code class="hljs">'+src+'</code></pre></div>';
  },
}});
const options={
  ALLOWED_TAGS:'h1 h2 h3 h4 h5 h6 hr p br a em strong del ul ol li blockquote pre code span button div table thead tbody tr th td'.split(' '),
  ALLOWED_ATTR:['class','href','rel','target','start','align','type'],
  ALLOW_DATA_ATTR:false, ALLOW_ARIA_ATTR:false
};
function renderBlock(t) {
  try {
    const safe=DOMPurify.sanitize(parser.parser([t]),options).trim();
    return t.type==="table" ? '<div class="table-scroll">'+safe+'</div>' : safe;
  }
  catch {return '<p>'+escape(t.raw)+'</p>';}
}
function blocks(text) {
  try {const tokens=parser.lexer(text);const out=tokens.filter(t=>t.type!=="space"&&t.type!=="def");out.links=tokens.links;return out;}
  catch {return [{type:"code",raw:text,text,lang:"text"}];}
}
function html(text) {
  return text ? blocks(text).map(renderBlock).join("") : "";
}
// Keep already rendered blocks, including scroll positions and focused controls.
// The lexer revisits earlier boundaries for GFM tables and reference definitions.
// Preview an unfinished inline span without inserting synthetic delimiters into
// the saved reply. Do not interpret markup inside code or completed spans.
function previewTail(t) {
  if(!t)return;
  if(t.type==="list") return previewTail(t.items.at(-1));
  if(!["paragraph","list_item","heading","text","blockquote"].includes(t.type) || !t.tokens?.length)return;
  const tail=t.tokens.at(-1);
  if(tail.tokens || tail.type==="list") return previewTail(tail);
  if(tail.type!=="text") return;
  const match=/(?:^|[\s(])(\*\*|__|`|~~|\*)([^\n`*_~]*)$/.exec(tail.raw);
  if(!match) return;
  const [,delimiter,content]=match;
  const start=tail.raw.length-content.length-delimiter.length;
  const prefix=tail.raw.slice(0,start);
  const rest=content.trimEnd();
  const temp=prefix+(rest ? delimiter+rest+delimiter+content.slice(rest.length) : "");
  const inline=Lexer.lexInline(temp);
  t.tokens.pop();
  for(const token of inline)t.tokens.push(token);
}
function stream(body) {
  let previous=[], source=null, links="";
  return (text,live) => {
    if (text===source && live) return;
    source=text;
    const tokens=blocks(text);
    const defs=JSON.stringify(tokens.links);
    let index=0;
    const next=[];
    for (const t of tokens) {
      const last=live && t===tokens.at(-1);
      const old=previous[index];
      const signature=t.type+"\n"+t.raw;
      if(old && old.signature===signature && old.last===last && links===defs && live) {
        next.push(old);index++;continue;
      }
      let token=t;
      if(last) { try {previewTail(t);} catch { /* Render the original block. */ } }
      if(last && t.type==="code" && /\n[ \t]*[`~]{1,2}$/.test(t.text)) {
        token={...t,text:t.text.replace(/\n[ \t]*[`~]{1,2}$/,"")};
      }
      if(last && t.type==="paragraph" && /^(?:`{1,2}|#{1,6}|\*{1,2})$/.test(t.raw.trim())) continue;
      const markup=renderBlock(token);
      if(!markup) continue;
      if(!old || old.markup!==markup) {
        const template=document.createElement('template');
        template.innerHTML=markup;
        let el=template.content.firstElementChild;
        if(!el || template.content.childNodes.length!==1) {
          el=document.createElement("div");
          el.append(template.content);
        }
        const node=body.children[index];
        if(!node) body.append(el);
        else if(node.classList.contains("code-block-wrap") && el.classList.contains("code-block-wrap")) {
          const pre=node.querySelector("pre"), left=pre.scrollLeft;
          const code=node.querySelector("code");
          code.replaceWith(el.querySelector("code"));
          node.querySelector(".code-block-bar span").textContent=el.querySelector(".code-block-bar span").textContent;
          pre.scrollLeft=left;
        } else node.replaceWith(el);
      }
      next.push({signature,last,markup});
      index++;
    }
    while(body.childElementCount>index) body.lastElementChild.remove();
    previous=next;links=defs;
  };
}
window.WizzaRender={html,stream};
