
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
const source=execFileSync(process.env.BVL_PYTHON || 'python3',['-c',`import ast,pathlib
tree=ast.parse(pathlib.Path("app.py").read_text(encoding="utf-8"))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="project_pages_js")
print(ast.literal_eval(fn.body[-1].value))`],{encoding:'utf8'});
const code='('+source+');';
function setup(hash='',mobile=true,embedded=false){
 const h={dataset:{},lang:'tr'}, listeners={}, nodes={}; let focus='', scrolled='', historyCalls=0, raf=[], timers=[], scrollCount=0;
 class E {
  constructor(id,props={}) {this.id=id;this.dataset=props;this.attrs={};this.textContent=id;this.span={textContent:'Language'};}
  setAttribute(k,v){this.attrs[k]=v;} removeAttribute(k){delete this.attrs[k];}
  focus(){focus=this.id;} scrollIntoView(){scrolled=this.id;scrollCount++;}
  matches(){return false;} querySelector(s){return s==='span'?this.span:null;} closest(s){return this.selectors?.includes(s)?this:null;}
 }
 const nav=['lab','about','results','dataset','protocol','support'].map(view=>{let e=new E('nav-'+view,{projectPage:view});e.classList={contains:k=>k==='bvl-project-open'};e.selectors=['.bvl-project-open,.bvl-archive-download'];return e;});
 for(const id of ['bvl-menu-toggle','bvl-lang-toggle','bvl-menu-items','bvl-about-title','bvl-results-title','bvl-dataset-title','bvl-protocol-title','bvl-support-title','bvl-scroll-top','bvl-map-pause','bvl-globe-pause','bvl-budget-open','bvl-budget-breakdown','bvl-budget-breakdown-heading']) {nodes[id]=new E(id);nodes[id].selectors=['#'+id];}
 nodes['bvl-menu-items'].dataset.bvlLocale='ko';
 const loc={hash,pathname:'/',search:'?example=1'};
 const callbacks={}; const winCallbacks={};
 const ctx={Element:E,document:{documentElement:h,body:{},getElementById:id=>nodes[id],querySelectorAll:s=>s.includes('[data-project-page]')?nav:[],querySelector:s=>s.includes('aria-current')?nav.find(x=>x.attrs['aria-current']==='page'):s.includes('lab')?nav[0]:null,addEventListener:(name,fn)=>((listeners[name]??=[]).push(fn)),scrollingElement:{scrollTo:()=>{}}},location:loc,history:{pushState:(_a,_b,u)=>{historyCalls++;loc.hash=u.startsWith('#')?u:'';}},window:{scrollY:0,scrollTo:()=>{scrolled='top'},matchMedia:()=>({matches:true}),addEventListener:(k,f)=>{winCallbacks[k]=f;},removeEventListener:(k,f)=>{if(winCallbacks[k]===f)delete winCallbacks[k];}},addEventListener:(k,f)=>{callbacks[k]=f;},requestAnimationFrame:f=>raf.push(f),MutationObserver:class {constructor(f){this.f=f;} observe(){callbacks.mutation=this.f;}},getComputedStyle:()=>({display:mobile?'block':'none'})};
 ctx.window.parent=embedded?{}:ctx.window;ctx.setTimeout=(f,delay)=>{timers.push({f,delay});return timers.length;};ctx.clearTimeout=()=>{};
 vm.runInNewContext(code,ctx)();
 const flush=()=>{for(let i=0;raf.length&&i<20;i++)raf.shift()();assert.equal(raf.length,0);};
 const click=el=>{for(const f of listeners.click??[])f({target:el});flush();};
 const escape=()=>{for(const f of listeners.keydown??[])f({key:'Escape'});flush();};
 flush();
 return {h,nodes,nav,click,escape,loc,callbacks,flush,ctx,winCallbacks,listeners,focus:()=>focus,scrolled:()=>scrolled,calls:()=>historyCalls,timers,scrollCount:()=>scrollCount};
}
let t=setup();assert.equal(t.h.lang,'ko');assert.equal(t.nav[0].attrs['aria-current'],'page');assert.equal(t.nodes['bvl-lang-toggle'].span.textContent,'\uC5B8\uC5B4');
t.click(t.nodes['bvl-menu-toggle']);assert.equal(t.h.dataset.bvlMenu,'1');
t.click(t.nodes['bvl-lang-toggle']);assert.equal(t.h.dataset.bvlMenu,'0');assert.equal(t.h.dataset.bvlLang,'1');t.escape();assert.equal(t.focus(),'bvl-lang-toggle');
t.click(t.nav[2]);assert.equal(t.loc.hash,'#bvl-results');assert.equal(t.focus(),'bvl-results-title');assert.equal(t.calls(),1);
t.click(t.nav[2]);assert.equal(t.calls(),1);
t.loc.hash='#bvl-about';t.callbacks.popstate();t.flush();assert.equal(t.h.dataset.bvlView,'about');assert.equal(t.focus(),'bvl-about-title');
for(const lang of ['en','tr','fr','zh-Hans']){t.nodes['bvl-menu-items'].dataset.bvlLocale=lang;t.callbacks.mutation();t.flush();assert.equal(t.h.lang,lang);assert.equal(t.h.dataset.bvlView,'about');}
t.click(t.nav[0]);assert.equal(t.loc.hash,'');assert.equal(t.scrolled(),'top');
t.click(t.nodes['bvl-map-pause']);assert.equal(t.h.dataset.bvlMapPaused,'1');assert.equal(t.nodes['bvl-map-pause'].attrs['aria-pressed'],'true');
t.click(t.nodes['bvl-map-pause']);assert.equal(t.h.dataset.bvlMapPaused,'0');assert.equal(t.nodes['bvl-map-pause'].attrs['aria-pressed'],'false');
t.ctx.window.scrollY=300;t.winCallbacks.scroll();assert.equal(t.h.dataset.bvlScrolled,'1');
t.click(t.nodes['bvl-scroll-top']);assert.equal(t.scrolled(),'top');assert.equal(t.focus(),'bvl-menu-toggle');
t.click(t.nodes['bvl-lang-toggle']);// actual language change event uses a native Element
t.nodes['bvl-menu-toggle'].selectors.push('.bvl-language');
for(const fn of t.listeners.change??[])fn({target:t.nodes['bvl-menu-toggle']});t.flush();
assert.equal(t.h.dataset.bvlLang,'0');assert.equal(t.focus(),'bvl-lang-toggle');
for(const [i,name] of ['about','results','dataset','protocol','support'].entries()){
 t.click(t.nav[i+1]);assert.equal(t.h.dataset.bvlView,name);assert.equal(t.nav.filter(n=>n.attrs['aria-current']==='page').length,1);assert.equal(t.focus(),'bvl-'+name+'-title');
}
t=setup('#bvl-protocol');assert.equal(t.h.dataset.bvlView,'protocol');assert.equal(t.focus(),'bvl-protocol-title');assert.equal(t.calls(),0);
t=setup('#bvl-unknown');assert.equal(t.h.dataset.bvlView,'lab');
assert.equal(t.ctx.document.title,'nav-lab | Bibliographic Verification Lab');
t=setup('#bvl-results',false);assert.equal(t.ctx.document.title,'nav-results | Bibliographic Verification Lab');
t.click(t.nodes['bvl-scroll-top']);assert.equal(t.scrolled(),'top');assert.equal(t.focus(),'nav-results');assert.equal(t.h.dataset.bvlView,'results');assert.equal(t.loc.hash,'#bvl-results');
t.nav[2].textContent='Araştırma sonuçları';t.nodes['bvl-menu-items'].dataset.bvlLocale='tr';t.callbacks.mutation();t.flush();
assert.equal(t.ctx.document.title,'Araştırma sonuçları | Bibliographic Verification Lab');
t.click(t.nav[0]);assert.equal(t.focus(),'nav-lab');assert.equal(t.ctx.document.title,'nav-lab | Bibliographic Verification Lab');
console.log('PASS: initial deep links, unknown route, 5 locales, route history, focus, menu exclusivity, Escape, home, no duplicate history.');


let embedded=setup('',true,true);
embedded.click(embedded.nav[5]);
assert.deepEqual(embedded.timers.map(x=>x.delay),[150,400,850,1600,2500,3800,4000]);
let before=embedded.scrollCount();
embedded.timers.shift().f(); assert.equal(embedded.scrollCount(),before+1);
for(const fn of embedded.listeners.wheel??[])fn({});
before=embedded.scrollCount();for(const t of embedded.timers.splice(0))t.f();assert.equal(embedded.scrollCount(),before);
embedded.click(embedded.nav[5]);embedded.click(embedded.nav[4]);before=embedded.scrollCount();
for(const t of embedded.timers.splice(0))t.f();assert.equal(embedded.scrollCount(),before);
console.log('PASS: bounded embedded Support correction and cancellation on interaction or route change.');

// Budget button uses the ordinary About route while opening the target
// disclosure and focusing its summary; the standard route keeps its own heading.
for (const origin of ['lab','about','results','dataset','protocol','support']) {
  const budget=setup(origin==='lab'?'':'#bvl-'+origin);
  budget.click(budget.nodes['bvl-budget-open']);
  assert.equal(budget.h.dataset.bvlView,'about');
  assert.equal(budget.loc.hash,'#bvl-about');
  assert.equal(budget.nodes['bvl-budget-breakdown'].open,true);
  assert.equal(budget.focus(),'bvl-budget-breakdown-heading');
  assert.equal(budget.scrolled(),'bvl-budget-breakdown-heading');
  const calls=budget.calls();budget.click(budget.nodes['bvl-budget-open']);
  assert.equal(budget.calls(),calls);
  budget.click(budget.nav[1]);assert.equal(budget.focus(),'bvl-about-title');
}
const embeddedBudget=setup('#bvl-results',true,true);
embeddedBudget.click(embeddedBudget.nodes['bvl-budget-open']);
assert.equal(embeddedBudget.focus(),'bvl-budget-breakdown-heading');
assert.deepEqual(embeddedBudget.timers.map(x=>x.delay),[150,400,850,1600,2500,3800,4000]);
embeddedBudget.timers.shift().f();assert.equal(embeddedBudget.scrolled(),'bvl-budget-breakdown-heading');
for(const fn of embeddedBudget.listeners.wheel??[])fn({});
const budgetScrollBefore=embeddedBudget.scrollCount();
for(const t of embeddedBudget.timers.splice(0))t.f();
assert.equal(embeddedBudget.scrollCount(),budgetScrollBefore);
console.log('PASS: budget detail shortcut from six views; focus, scroll, native disclosure, history, bounded embedded correction/cancellation.');

// Globally shared globe pause is independent of the map and retained on rerender.
const motion=setup();
motion.click(motion.nodes['bvl-globe-pause']);
assert.equal(motion.nodes['bvl-globe-pause'].attrs['aria-pressed'],'true');
assert.equal(motion.nodes['bvl-map-pause'].attrs['aria-pressed'],'false');
motion.click(motion.nodes['bvl-map-pause']);
assert.equal(motion.nodes['bvl-map-pause'].attrs['aria-pressed'],'true');
assert.equal(motion.nodes['bvl-globe-pause'].attrs['aria-pressed'],'true');
motion.click(motion.nodes['bvl-globe-pause']);
assert.equal(motion.nodes['bvl-globe-pause'].attrs['aria-pressed'],'false');
assert.equal(motion.nodes['bvl-map-pause'].attrs['aria-pressed'],'true');
motion.nodes['bvl-menu-items'].dataset.bvlLocale='fr';motion.callbacks.mutation();motion.flush();
assert.equal(motion.nodes['bvl-globe-pause'].attrs['aria-pressed'],'false');
assert.equal(motion.nodes['bvl-map-pause'].attrs['aria-pressed'],'true');
// A language/content replacement while the user has opened the budget target
// retains the disclosure. A deliberate collapse cancels that intent.
const reloadBudget=setup();
reloadBudget.click(reloadBudget.nodes['bvl-budget-open']);
const old=reloadBudget.nodes['bvl-budget-breakdown'];
reloadBudget.nodes['bvl-budget-breakdown']=new old.constructor('bvl-budget-breakdown');
reloadBudget.nodes['bvl-budget-breakdown'].open=false;
reloadBudget.callbacks.mutation();reloadBudget.flush();
assert.equal(reloadBudget.nodes['bvl-budget-breakdown'].open,true);
assert.equal(reloadBudget.focus(),'bvl-budget-breakdown-heading');
reloadBudget.click(reloadBudget.nodes['bvl-budget-breakdown-heading']);
reloadBudget.nodes['bvl-budget-breakdown'].open=false;
reloadBudget.nodes['bvl-budget-breakdown']=new old.constructor('bvl-budget-breakdown');
reloadBudget.nodes['bvl-budget-breakdown'].open=false;
reloadBudget.callbacks.mutation();reloadBudget.flush();
assert.equal(reloadBudget.nodes['bvl-budget-breakdown'].open,false);
console.log('PASS: independent globe/map pause and budget disclosure survives locale rerender, respecting deliberate collapse.');
