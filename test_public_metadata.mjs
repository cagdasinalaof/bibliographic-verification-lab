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

// Exercise the installed observer with controlled mutation records. This
// supplements the one-shot reconciliation test without browser dependencies.
Elem.prototype.nodeType=1;
Elem.prototype.matches=function(selector){return selector.split(',').some(s=>{
  const m=s.match(/^([a-z]+)\[([a-z]+)="([^"]+)"\]$/);
  return m&&this.tag===m[1]&&this.attrs[m[2]]===m[3];
})};
const installed=[];
class Observer {
 constructor(fn){this.fn=fn;this.on=false;this.disconnects=0;installed.push(this)}
 observe(target,opts){this.target=target;this.opts=opts;this.on=true}
 disconnect(){this.on=false;this.disconnects++}
 fire(records){if(this.on)this.fn(records)}
}
let when=100;
let deferred;
document.addEventListener=(name,fn,opts)=>{assert.equal(name,'DOMContentLoaded');assert.equal(opts.once,true);deferred=fn};
vm.runInNewContext(src,{document,MutationObserver:Observer,performance:{now:()=>when}});
assert.equal(installed.length,1,'body observer deferred until body exists');
assert.equal(typeof deferred,'function');
const watcher=installed[0];
const initial=watcher.disconnects;
watcher.fire([{type:'childList',addedNodes:[new Elem('style')],removedNodes:[]}]);
assert.equal(watcher.disconnects,initial,'unrelated stylesheet churn ignored');
const late=new Elem('link',{rel:'canonical',href:'https://example.invalid/late'});
head.append(late);
watcher.fire([{type:'childList',addedNodes:[late],removedNodes:[]}]);
assert.equal(watcher.disconnects,initial+1);
assert.equal(one('link[rel="canonical"]','href'),'https://cagdasinal-bibliographic-verification-demo.hf.space/');
assert.ok(watcher.on,'reconnected after one known correction');
// In-place changes that make the previously managed link stop matching the
// selector are still detected through its tracked identity.
const existing=head.querySelectorAll('link[rel="canonical"]')[0];
existing.setAttribute('rel','alternate');
watcher.fire([{type:'attributes',target:existing}]);
assert.equal(one('link[rel="canonical"]','href'),'https://cagdasinal-bibliographic-verification-demo.hf.space/');
for(let i=0;i<30;i++){
 const late=new Elem('link',{rel:'canonical',href:'https://example.invalid/conflict'});
 head.append(late);watcher.fire([{type:'childList',addedNodes:[late],removedNodes:[]}]);
 if(!watcher.on)break;
}
assert.equal(watcher.on,false,'persistent competing head writer trips finite burst guard');
assert.ok(watcher.disconnects<=25);
console.log('Metadata watcher: unrelated churn ignored, late canonical repaired, finite conflict guard and deferred body observer');

// The framework translates its Settings button using browser locale, not
// the app radio. Strip alt only when it repeats an existing visible or
// explicit accessible button name, and preserve all meaningful alt text.
const localized=['Settings','Ayarlar','설정','Paramètres','设置'];
const images=localized.map(name=>{
 const button={textContent:name,getAttribute:()=>null};
 const img=new Elem('img',{alt:name});
 img.matches=s=>s.includes('button.settings img[alt]');
 img.closest=s=>s==='button'?button:null;
 return img;
});
const meaning=new Elem('img',{alt:'Meaningful illustration'});
meaning.matches=s=>s.includes('button.settings img[alt]');
meaning.closest=s=>s==='button'?{textContent:'Different button label',getAttribute:()=>null}:null;
const settingsBody={nodeType:1,matches:()=>false,closest:()=>null,querySelectorAll:s=>s.includes('button.settings img[alt]')?[...images,meaning]:[]};
vm.runInNewContext(src,{document:{...document,body:settingsBody,getElementById:()=>null},MutationObserver:Observer,performance:{now:()=>100}});
for(const image of images)assert.equal(image.getAttribute('alt'),'');
assert.equal(meaning.getAttribute('alt'),'Meaningful illustration');
console.log('Five browser-localised Settings names preserved while redundant alt text is removed; meaningful alt unchanged');
