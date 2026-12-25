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
import katex from "katex";

// Preserve TeX before Markdown consumes backslashes, underscores and stars.
const displayOpen = /\$\$|\\\[|\\begin\{(?:equation|align|alignat|gather|multline|displaymath)\*?\}/;
const inlineOpen = /\$|\\[\[(]|\\begin\{(?:equation|align|alignat|gather|multline|displaymath)\*?\}/;
function readMath(src, block = false) {
  const indent = block ? /^ {0,3}/.exec(src)[0].length : 0;
  const text = src.slice(indent);
  if (text[0] !== "$" && text[0] !== "\\") return;
  // A standalone LaTeX formula may arrive without delimiters.
  if (block && /^\\(?:boxed|[dt]?frac|sqrt|sum|int|prod|lim|binom|begin\{(?:[bpvBV]?matrix|cases|aligned)\})(?![a-zA-Z])/.test(text)) {
    const line = /^[^\n]+/.exec(text)[0];
    if (line.length <= 16384 && !/[\x60$]|\\[([]/.test(line) && !/[a-zA-Z]{4,}/.test(line.replace(/\\[a-zA-Z]+|\{[a-zA-Z]+\}/g,""))) {
      return {type:"mathBlock",raw:src.slice(0,indent+line.length),tex:line,display:true};
    }
  }
  const open = (block ? displayOpen : inlineOpen).exec(text);
  if (!open || open.index !== 0) return;
  const left = text.startsWith("$$") ? "$$" : open[0];
  const env = left.startsWith("\\begin");
  const right = env ? left.replace("begin","end") : left === "\\(" ? "\\)" : left === "\\[" ? "\\]" : left;
  const single = left === "$";
  if (single && /\s/.test(text[1])) return;
  const limit = Math.min(text.length, 16384);
  let end = left.length;
  for (; end < limit; end++) {
    if (text.startsWith(right,end)) break;
    if (text[end] === "\x60" || (single && text[end] === "\n")) return;
    if (text[end] === "\\") end++;
  }
  if (end >= limit || (single && (/\s/.test(text[end-1]) || /[\d$]/.test(text[end+1])))) return;
  const stop = end + right.length;
  const newline = block ? /^[ \t]*(?:\n|$)/.exec(text.slice(stop)) : null;
  if (block && !newline) return;
  const tex = env ? text.slice(0,stop) : text.slice(left.length,end).trim();
  if (!tex || (single && /^\d[\d,.]*\s+[A-Za-z]{2,}/.test(tex))) return;
  const raw = src.slice(0,indent+stop+(newline ? newline[0].length : 0));
  return {type:block?"mathBlock":"mathInline",raw,tex,display:!single && left !== "\\("};
}

// Only trusted KaTeX output is inserted after Markdown sanitization. Input
// cannot create a slot because raw HTML is escaped by the Markdown renderer.
let slots;
function mathSlot({tex,display,raw}) {
  const id = slots.push({tex,display,raw})-1;
  return '<span class="wizza-equation-'+id+'"></span>';
}
const mathExtensions = [
  {name:"mathBlock",level:"block",
   start(src) { return src.search(/\n(?= {0,3}(?:\$\$|\\\[|\\begin\{))/)+1 || undefined; },
   tokenizer(src) { return readMath(src,true); },renderer:mathSlot},
  {name:"mathInline",level:"inline",
   start(src) { const i=src.search(inlineOpen); return i<0?undefined:i; },
   tokenizer(src) { return readMath(src); },renderer:mathSlot}
];
let stylesReady=false;
function formula({tex,display,raw}) {
  if(tex.length>16384) return escape(raw);
  try {
    const result=katex.renderToString(tex,{displayMode:display,trust:false,
      throwOnError:true,strict:"ignore",maxSize:20,maxExpand:500,output:"htmlAndMathml"});
    if(!stylesReady){
      const style=document.createElement("style");
      style.textContent=mathCss;
      document.head.append(style);
      stylesReady=true;
    }
    return '<span class="'+(display?"equation-block":"equation-inline")+'">'+result+'</span>';
  } catch { return escape(raw); }
}

const parser=new Marked({extensions:mathExtensions,gfm:true,breaks:true,async:false,renderer:{
  html({text}) { return escape(text); },
  image({text}) { return escape(text); },
  link({href,tokens}) {
    const label=this.parser.parseInline(tokens);
    return /^https?:\/\//i.test(href) ? '<a target="_blank" rel="noopener noreferrer" href="'+escape(href)+'">'+label+'</a>' : label;
  },
  codespan({text}) { return '<code class="inline-code">'+escape(text)+'</code>'; },
  code({text,lang}) {
    const language=languageName(lang,text);
    if (["math","tex","latex"].includes(language)) {
      const body=text.trim(), token=readMath(body);
      return mathSlot({tex:token?.raw===body?token.tex:body,display:true,raw:text});
    }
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
    slots=[];
    let safe=DOMPurify.sanitize(parser.parser([t]),options).trim();
    if(slots.length) safe=safe.replace(/<span class="wizza-equation-(\d+)"><\/span>/g,
      (_,i)=>formula(slots[i]));
    return t.type==="table" ? '<div class="table-scroll">'+safe+'</div>' : safe;
  }
  catch {return '<p>'+escape(t.raw)+'</p>';}
  finally {slots=null;}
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
// Keep plain-text user messages and reasoning literal outside math.
function plain(text) {
  const start = new RegExp(inlineOpen.source+"|\\x60+|~{3,}", "g");
  let out="", last=0, match;
  while ((match=start.exec(text))) {
    const delimiter=match[0], i=match.index;
    if (delimiter[0]==="\x60" || delimiter[0]==="~") {
      const end=text.indexOf(delimiter,start.lastIndex);
      if(end<0) break;
      start.lastIndex=end+delimiter.length;
      continue;
    }
    if (text[i-1]==="\\") continue;
    const token=readMath(text.slice(i));
    if (!token) continue;
    out+=escape(text.slice(last,i))+formula(token);
    last=start.lastIndex=i+token.raw.length;
  }
  return out+escape(text.slice(last));
}
window.WizzaRender={html,stream,plain};
