const fs=require("node:fs"), path=require("node:path");
const out=path.resolve(__dirname,"../../web");
const langs="javascript typescript python cpp c csharp java go rust ruby php swift kotlin scala lua sql bash powershell shell dockerfile json yaml xml css scss markdown ini diff plaintext graphql dart r perl kotlin nginx makefile objectivec vbnet".split(" ");
const setup=[...new Set(langs)].map(k=>'hljs.registerLanguage("'+k+'",require("highlight.js/lib/languages/'+k+'"));').join("\n");
// All desktop shells already serve chat-render.js. Keep math fully offline.
const dist=path.join(__dirname,"node_modules/katex/dist");
const mathCss=fs.readFileSync(path.join(dist,"katex.min.css"),"utf8").replace(
  /src:url\((fonts\/KaTeX_[\w-]+\.woff2)\)[^}]+/g,
  (_,file)=>'src:url(data:font/woff2;base64,'+fs.readFileSync(path.join(dist,file)).toString('base64')+') format("woff2")'
);
if(mathCss.includes("url(fonts/"))throw Error("Unexpected external math font");
require('esbuild').buildSync({
  stdin:{contents:'const hljs = require("highlight.js/lib/core");\n'+setup+'\nconst mathCss='+JSON.stringify(mathCss)+';\n'+fs.readFileSync('render.js','utf8'),resolveDir:__dirname},
  outfile:path.join(out,'chat-render.js'),bundle:true,minify:true,platform:'browser',target:'es2022',legalComments:'inline'
});
fs.copyFileSync("node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2",path.join(out,"inter-latin.woff2"));
const licenses=["katex/LICENSE","marked/LICENSE.md","dompurify/LICENSE","dompurify/LICENSE-MPL","highlight.js/LICENSE","@fontsource-variable/inter/LICENSE"];
fs.writeFileSync(path.join(out,"chat-licenses.txt"),licenses.map(n=>n+"\n"+fs.readFileSync("node_modules/"+n,"utf8")).join("\n\n"));

