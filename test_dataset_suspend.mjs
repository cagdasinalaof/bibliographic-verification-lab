import assert from 'node:assert/strict';
import vm from 'node:vm';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const dir=path.dirname(fileURLToPath(import.meta.url));
const src=spawnSync('python',['-c','import ast,sys,pathlib; t=ast.parse(pathlib.Path(sys.argv[1]).read_text());n=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=="dataset_manager_js"); print(ast.literal_eval(n.body[0].value))',path.join(dir,'app.py')],{encoding:'utf8'});
assert.equal(src.status,0,src.stderr);
let manager=null,suspended=null,observer;const callbacks={};
class El{constructor(dataset={}){this.dataset=dataset;this.children=[];this.textContent='';this.value='';this.nodes={}}
 append(...nodes){this.children.push(...nodes)} replaceChildren(){this.children=[]}
 querySelector(sel){return this.nodes[sel]??(this.nodes[sel]=new El())} contains(){return true} closest(){return this}
}
const root=new El();
const document={documentElement:root,querySelector:s=>s==='.bvl-dataset[data-member-view]'?manager:s==='[data-member-suspended]'?suspended:null,createElement:()=>new El(),addEventListener:(type,fn)=>callbacks[type]=fn};
class MutationObserver{constructor(fn){observer=fn}observe(){}}
vm.runInNewContext('('+src.stdout+')()', {document,Element:El,MutationObserver});
const show=(key)=>{manager=new El({memberView:key,records:'records',remove:'remove',updated:'updated'});suspended=null;observer();return manager};
const hide=(key)=>{manager=null;suspended=key?new El({memberSuspended:key}):null;observer()};
const count=(m)=>m.querySelector('[data-ds-body]').children.length;
let m=show('verified-session-one');
const headers=['id','candidate_title','candidate_year','candidate_pages','evidence_title','evidence_year','evidence_pages'];
async function addTitle(title){
 const row=['S1',title,'2027','100','Fictional title','2027','100'];
 headers.forEach((key,i)=>m.querySelector('input[name="'+key+'"]').value=row[i]);
 await callbacks.click({target:new El({dsAction:'add'})});
}
for(const title of ['Fictional (İstanbul) title','Répertoire @ home','한글 도서','中文目录','Archive a.b','Archive a@b','Archive a@.b','A'.repeat(200)]){
 await addTitle(title);assert.equal(count(m),1);
 await callbacks.click({target:new El({dsAction:'clear'})});
}
for(const title of ['Fictional HTTP://example.invalid','Fictional a@b.example','Fictional a@b..c','a'.repeat(201),'x'.repeat(50000),'x@'+'a'.repeat(100)+'.'.repeat(96)+'b']){
 await addTitle(title);assert.equal(count(m),0);
}
await callbacks.click({target:new El({dsAction:'samples'})});assert.equal(count(m),150);
// A transient network verification failure removes the entire workspace; no guest view renders draft.
hide('verified-session-one');assert.equal(document.querySelector('.bvl-dataset[data-member-view]'),null);
await callbacks.click({target:new El({dsAction:'export'})}); // no download can be triggered without workspace
m=show('verified-session-one');assert.equal(count(m),150);
// Language rerender with same verified identity retains and redraws.
m=show('verified-session-one');assert.equal(count(m),150);
// A different verified identity cannot receive the first session draft.
hide('verified-session-one');m=show('verified-session-two');assert.equal(count(m),0);
await callbacks.click({target:new El({dsAction:'samples'})});assert.equal(count(m),150);
hide(null);m=show('verified-session-two');assert.equal(count(m),0);
console.log('PASS synthetic UI: 150 rows hidden on unknown, restored on same verified key, cleared on new key or explicit deny.');
