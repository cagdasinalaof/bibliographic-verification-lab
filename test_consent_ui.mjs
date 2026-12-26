import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const cls=()=>{const s=new Set();return{add:x=>s.add(x),remove:x=>s.delete(x),contains:x=>s.has(x),toggle:(x,v)=>{if(v)s.add(x);else s.delete(x);return v;}}}
for(const standalone of [true,false]){
  const root={classList:cls()}, handlers={};let configured=0,accepted=0,rejected=0;
  const box={open:true,classList:cls(),querySelector:()=>({textContent:''})};
  class Element{
    constructor(action){this.action=action;this.dataset={bvlAnalyticsAction:action,bvlAnalyticsStatus:action};this.disabled=false}
    closest(selector){if(selector==='.bvl-privacy')return box;if(selector==='[data-bvl-privacy-settings]')return this.action==='settings'?this:null;if(selector==='[data-bvl-analytics-action]')return this.action!=='settings'?this:null;return null}
  }
  const window={BiblioAnalytics:{configure:()=>configured++,accept:()=>accepted++,reject:async()=>rejected++}};
  window.top=standalone?window:{};
  const document={documentElement:root,addEventListener:(name,fn)=>handlers[name]=fn};
  const ctx={window,document,Element};vm.createContext(ctx);vm.runInContext(fs.readFileSync('analytics_consent.js','utf8'),ctx);
  assert(root.classList.contains(standalone?'bvl-consent-standalone':'bvl-consent-embedded'));
  assert.equal(configured,0);assert.equal(accepted,0);
  await handlers.click({target:new Element('reject')});assert.equal(configured,0);assert.equal(accepted,0);assert.equal(rejected,1);
  assert(root.classList.contains('bvl-consent-decided'));assert.equal(box.open,false);
  // Simulate a language rerender creating a new details element with open=true.
  box.open=true;let prevented=0;
  await handlers.click({target:new Element('settings'),preventDefault:()=>prevented++});
  assert.equal(prevented,1);assert.equal(box.open,true);assert(box.classList.contains('bvl-privacy-reopened'));
  await handlers.click({target:new Element('settings'),preventDefault:()=>prevented++});
  assert.equal(box.open,false);assert(!box.classList.contains('bvl-privacy-reopened'));
}
console.log('PASS standalone footer / embedded fallback, no configure on load/reject, dismissal, persistent privacy settings reopening after locale change.');
