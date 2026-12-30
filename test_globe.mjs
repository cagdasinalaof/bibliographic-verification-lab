import vm from 'node:vm';
import fs from 'node:fs';
import assert from 'node:assert/strict';

class Node {
 constructor(tag){this.tagName=tag;this.childNodes=[];this.attributes={};this.dataset={};this.handlers=new Map();this.classes=new Set();this.hidden=true;this.classList={add:(x)=>this.classes.add(x),remove:x=>this.classes.delete(x),toggle:(x,on)=>on?this.classes.add(x):this.classes.delete(x)};}
 append(...v){this.childNodes.push(...v)}
 replaceChildren(...v){this.childNodes=v}
 contains(node){return this.childNodes.includes(node)||this.childNodes.some(x=>x.contains(node))}
 setAttribute(k,v){this.attributes[k]=String(v)}
 addEventListener(k,f){this.handlers.set(k,f)}
 removeEventListener(k,f){if(this.handlers.get(k)===f)this.handlers.delete(k)}
 emit(type,props={}){this.handlers.get(type)?.({type,pointerId:1,pointerType:'mouse',button:0,clientX:240,clientY:240,preventDefault(){},...props})}
 setPointerCapture(){}
 getBoundingClientRect(){return {width:480}}
 closest(){return this.banner||null}
 querySelector(s){return this.selectors?.[s]||null}
}
let t=0,id=0,q=new Map(),reduced=false;
const doc=new Node('document');doc.readyState='loading';doc.hidden=false;doc.createElementNS=(_,name)=>new Node(name);
const ctx=vm.createContext({console,document:doc,performance:{now:()=>t},requestAnimationFrame:f=>{q.set(++id,f);return id},cancelAnimationFrame:i=>q.delete(i),matchMedia:()=>({matches:reduced,addEventListener(){},removeEventListener(){}})});
ctx.window=ctx;
for(const file of ['d3-array.min.js','d3-geo.min.js','topojson-client.min.js','world-atlas.js','globe.js'])vm.runInContext(fs.readFileSync(new URL('./inal_globe/'+file,import.meta.url),'utf8'),ctx);
assert.equal(ctx.INAL_WORLD_ATLAS.objects.countries.geometries.length,177);
const stage=new Node('div'),toggle=new Node('button'),reset=new Node('button'),root=new Node('div');root.banner=new Node('section');root.selectors={'.bvl-ig-stage':stage,'[data-ig-toggle]':toggle,'[data-ig-reset]':reset};
root.dataset={label:'Interactive globe',hint:'Keyboard or mouse',pause:'Pause',play:'Play'};
const step=(n=1)=>{for(let i=0;i<n;i++){t+=20;const batch=[...q.values()];q.clear();batch.forEach(f=>f(t));}};
let widget=ctx.BVLGlobe.mount(root);
const state=()=>Array.from(widget.state().rotation);
const scene=stage.childNodes[0],land=scene.childNodes.find(x=>x.attributes.class==='bvl-ig-land');
assert(land.attributes.d.length>1000);assert.equal(root.hidden,false);
assert.equal(scene.attributes.tabindex,'0');assert.equal(toggle.attributes['aria-pressed'],'true');
let before=state();step(30);assert.notDeepEqual(state(),before,'autoplay');
toggle.emit('click');before=state();step(30);assert.deepEqual(state(),before,'pause');assert.equal(q.size,0,'paused rendering stops');
scene.emit('keydown',{key:'ArrowRight'});assert.notDeepEqual(state(),before,'keyboard');
before=state();scene.emit('pointerdown');scene.emit('pointermove',{clientX:340,clientY:270});scene.emit('pointerup');step();assert.notDeepEqual(state(),before,'mouse drag');
before=state();scene.emit('pointerdown',{pointerType:'touch'});scene.emit('pointermove',{pointerType:'touch',clientX:280,clientY:250});scene.emit('pointerup',{pointerType:'touch'});step();assert.notDeepEqual(state(),before,'touch drag');
reset.emit('click');assert.deepEqual(state(),[-27.14,-30]);
toggle.emit('click');before=state();step(100);assert.deepEqual(state(),before,'hold after interaction');step(100);assert.notDeepEqual(state(),before,'resume');
widget.setActive(false);before=state();step(30);assert.deepEqual(state(),before);assert.equal(root.hidden,true);
widget.setActive(true);assert.equal(root.hidden,false);
widget.destroy();assert.equal(q.size,0);assert.equal(stage.childNodes.length,0);assert.equal(doc.handlers.has('visibilitychange'),false);
reduced=true;widget=ctx.BVLGlobe.mount(root);assert.equal(widget.state().rotating,false);assert.equal(toggle.attributes['aria-pressed'],'false');step(40);assert.deepEqual(state(),[-27.14,-30]);assert.equal(q.size,0);
assert.equal(widget.intact(),true);
// A surviving Gradio root can contain an overwritten stage or new controls.
stage.replaceChildren();assert.equal(widget.intact(),false);widget.destroy();
widget=ctx.BVLGlobe.mount(root);assert.equal(widget.intact(),true);
root.dataset.label='Translated globe';assert.equal(widget.intact(),false);widget.destroy();
widget=ctx.BVLGlobe.mount(root);assert.equal(widget.intact(),true);
root.selectors['[data-ig-toggle]']=new Node('button');assert.equal(widget.intact(),false);
widget.destroy();
console.log('PASS: actual D3 and Natural Earth geodata; autoplay, pause, keyboard, mouse/touch, hold/resume, reset, hidden route suspend, cleanup, reduced-motion (deterministic DOM simulation).');
