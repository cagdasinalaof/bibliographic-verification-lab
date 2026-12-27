/* Run actual static app navigation JavaScript in a synthetic DOM, never a live endpoint. */
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {execFileSync} from 'node:child_process';

const source=execFileSync('python3',['-c',`import ast,pathlib
tree=ast.parse(pathlib.Path("app.py").read_text(encoding="utf-8"))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="project_pages_js")
print(ast.literal_eval(fn.body[0].value))`],{encoding:'utf8'});
const events={},winEvents={},attrs={},scrolls=[];
class Element {
 constructor(page,id){this.dataset=page?{projectPage:page}:{};this.id=id;this.classList={contains:(x)=>x==='bvl-project-open'&&!!page};this.attributes={};}
 closest(s){if(s==='#'+this.id)return this;if(s==='.bvl-project-open,.bvl-archive-download'&&this.dataset.projectPage)return this;if(s==='.bvl-language'&&this.id==='language-radio')return this;return null;}
 matches(){return false;}
 setAttribute(name,value){this.attributes[name]=value;}
 removeAttribute(name){delete this.attributes[name];}
}
const buttons=['lab','about','results','dataset','protocol'].map(p=>new Element(p));
const menu=new Element(null,'bvl-menu-toggle'), lang=new Element(null,'bvl-lang-toggle'), up=new Element(null,'bvl-scroll-top'), radio=new Element(null,'language-radio');
const html={dataset:{},scrollTop:0};
const pages=Object.fromEntries(buttons.slice(1).map(b=>['bvl-'+b.dataset.projectPage+'-page',{scrollIntoView:(options)=>scrolls.push([b.dataset.projectPage,options])}]));
const document={documentElement:html,body:{},scrollingElement:{scrollTo:()=>scrolls.push(['document-top'])},
 querySelectorAll:(s)=>s==='[data-project-page]'?buttons:[],
 getElementById:(id)=>id===menu.id?menu:id===lang.id?lang:pages[id],
 addEventListener:(name,fn)=>(events[name]??=[]).push(fn)};
const window={scrollY:0,addEventListener:(name,fn)=>winEvents[name]=fn,scrollTo:(options)=>scrolls.push(['top',options]),matchMedia:()=>({matches:false})};
class MutationObserver{constructor(){} observe(){}}
const ctx={document,window,Element,MutationObserver,requestAnimationFrame:fn=>fn(),URL};
vm.createContext(ctx);vm.runInContext('('+source+')()',ctx);
function fire(name,target,key){for(const fn of events[name]??[])fn({target,key});}
assert.equal(html.dataset.bvlView,'lab');
assert.equal(buttons[0].attributes['aria-current'],'page');
fire('click',menu);assert.equal(menu.attributes['aria-expanded'],'true');
for(const b of buttons.slice(1)){
 fire('click',b);
 assert.equal(html.dataset.bvlView,b.dataset.projectPage);
 assert.equal(b.attributes['aria-current'],'page');
 assert.equal(menu.attributes['aria-expanded'],'false');
 assert.equal(scrolls.at(-1)[0],b.dataset.projectPage);
 assert.equal(buttons.filter(x=>x.attributes['aria-current']==='page').length,1);
}
fire('click',buttons[0]);
assert.equal(html.dataset.bvlView,'lab');
assert.equal(scrolls.at(-2)[0],'top');assert.equal(scrolls.at(-2)[1].top,0);
assert.equal(buttons[0].attributes['aria-current'],'page');
window.scrollY=300;winEvents.scroll();assert.equal(html.dataset.bvlScrolled,'1');
fire('click',up);assert.equal(scrolls.at(-2)[0],'top');
fire('click',lang);assert.equal(lang.attributes['aria-expanded'],'true');
fire('change',radio);assert.equal(lang.attributes['aria-expanded'],'false');
fire('click',menu);fire('click',lang);fire('keydown',null,'Escape');
assert.equal(menu.attributes['aria-expanded'],'false');assert.equal(lang.attributes['aria-expanded'],'false');
console.log('PASS actual project navigation JS: five sections, aria-current, mobile menus, escape, back-to-lab and scroll-to-top');
