import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const src=fs.readFileSync(new URL('./public_metadata.js',import.meta.url),'utf8');
let items=[];
class Elem {
 constructor(tag, attrs={}){this.tag=tag;this.attrs=attrs;this.isConnected=false}
 setAttribute(k,v){this.attrs[k]=v}
 getAttribute(k){return this.attrs[k]??null}
 remove(){items=items.filter(x=>x!==this);this.isConnected=false}
}
const head={append(el){el.isConnected=true;items.push(el)},querySelectorAll(sel){
 return items.filter(el=>sel.split(',').some(s=>{
 const match=s.match(/^([a-z]+)\[([a-z]+)="([^"]+)"\]$/);
 return match&&el.tag===match[1]&&el.attrs[match[2]]===match[3]
 }))
}}
const put=(tag,attrs)=>head.append(new Elem(tag,attrs));
put('meta',{property:'og:title',content:'Gradio'});put('meta',{property:'og:url',content:'{url}'});
put('meta',{property:'og:image',content:'https://raw.githubusercontent.com/gradio-app/gradio/main/js/_website/src/lib/assets/img/header-image.jpg'});
put('meta',{name:'twitter:creator',content:'@Gradio'});put('meta',{name:'twitter:card',content:'summary_large_image'});
put('meta',{name:'description',content:'duplicate 1'});put('meta',{name:'description',content:'duplicate 2'});
put('meta',{name:'viewport',content:'unchanged'});
put('link',{rel:'ard',href:'https://example.invalid/old'});put('link',{rel:'ard',href:'https://example.invalid/duplicate'});
const document={head,createElement:tag=>new Elem(tag)};
vm.runInNewContext(src,{document});
vm.runInNewContext(src,{document}); // idempotent
const one=(s,k)=>{const matches=head.querySelectorAll(s);assert.equal(matches.length,1,s);return matches[0].getAttribute(k)};
assert.equal(one('meta[property="og:title"]','content'),'Bibliographic Verification Lab');
assert.equal(one('meta[property="og:url"]','content'),'https://cagdasinal-bibliographic-verification-demo.hf.space/');
assert.equal(one('link[rel="canonical"]','href'),'https://cagdasinal-bibliographic-verification-demo.hf.space/');
assert.equal(one('link[rel="ard"]','href'),'https://cagdasinal-bibliographic-verification-demo.hf.space/.well-known/ard.json');
assert.match(one('meta[name="description"]','content'),/fictional library catalogue/);
assert.equal(one('meta[name="twitter:card"]','content'),'summary');
assert.equal(head.querySelectorAll('meta[property="og:image"],meta[name="twitter:creator"]').length,0);
assert.equal(one('meta[name="viewport"]','content'),'unchanged');
console.log('Hydrated head metadata: static, deduplicated, idempotent, platform defaults removed selectively');
