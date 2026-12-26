import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
let sent=[],handlers={},browserHandlers={};
class Element {
 constructor(action,box){this.dataset={bvlAnalyticsAction:action,bvlAnalyticsStatus:action};this.box=box;this.disabled=false;}
 closest(selector){return selector==="[data-bvl-analytics-action]"?this:selector===".bvl-privacy"?this.box:null;}
}
const window={addEventListener:(name,fn)=>browserHandlers[name]=fn},document={get referrer(){return 'https://www.google.com/private?secret=1'},addEventListener:(name,fn)=>handlers[name]=fn};
const ctx={window,document,Element,URL,crypto:{randomUUID:()=> '12345678-1234-4123-8123-123456789abc'},performance:{now:()=>1000},fetch:async(url,opts)=>{sent.push({url,data:JSON.parse(opts.body),opts});return {ok:true};}};
vm.createContext(ctx);vm.runInContext(fs.readFileSync('analytics_client.js','utf8'),ctx);vm.runInContext(fs.readFileSync('analytics_consent.js','utf8'),ctx);
assert.equal(sent.length,0);
const box={open:true,querySelector:()=>({textContent:''})};
await handlers.click({target:new Element("reject",box)});
assert.equal(sent.length,0);
assert.equal(box.open,false);
box.open=true;await handlers.click({target:new Element("accept",box)});
assert.equal(sent.length,1);assert.equal(sent[0].data.event,'start');assert.equal(sent[0].data.referrer,'https://www.google.com');assert.equal(sent[0].opts.credentials,'omit');assert(!JSON.stringify(sent).includes('secret='));
browserHandlers.pagehide();assert.equal(sent[1].data.event,'end');
box.open=true;await handlers.click({target:new Element("reject",box)});
assert.equal(sent[2].data.event,'revoke');browserHandlers.pagehide();assert.equal(sent.length,3);
assert.equal(box.open,false);
console.log('PASS no network until explicit accept, initial rejection silent, sanitized referrer, credentials omitted, revoke and no subsequent end.');
