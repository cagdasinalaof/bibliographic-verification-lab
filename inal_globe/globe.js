/* INAL Obsidian Globe – original BVL compact adapter. MIT. */
(function(global){
 'use strict';
 if(global.BVLGlobe) return;
 const NS='http://www.w3.org/2000/svg';
 const wrap=v=>((v+180)%360+360)%360-180;
 const clamp=v=>Math.max(-90,Math.min(90,v));
 const home=[-27.14,-30];
 let sequence=0,rotationPreference=null;
 const make=(name,attrs={})=>{
   const el=document.createElementNS(NS,name);
   for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
   return el;
 };
 function mount(root,opts={}){
   const d3=global.d3,topo=global.topojson,data=global.INAL_WORLD_ATLAS;
   if(!root||!d3||!topo||!data)return null;
   const stage=root.querySelector('.bvl-ig-stage'),toggle=root.querySelector('[data-ig-toggle]'),reset=root.querySelector('[data-ig-reset]');
   if(!stage||!toggle||!reset)return null;
   const localeKey=()=>[root.dataset.label,root.dataset.hint,root.dataset.pause,root.dataset.play].join('\u001f');
   const mountedLocale=localeKey();
   const gradientId='bvl-ig-ocean-'+(++sequence);
   const scene=make('svg',{viewBox:'0 0 480 480',role:'img',tabindex:'0','aria-label':root.dataset.label+'. '+root.dataset.hint});
   const defs=make('defs'),gradient=make('radialGradient',{id:gradientId,cx:'39%',cy:'28%',r:'76%'});
   gradient.append(make('stop',{offset:'0%','stop-color':'#17414c'}),make('stop',{offset:'100%','stop-color':'#081b2b'}));defs.append(gradient);
   const ocean=make('path',{class:'bvl-ig-ocean',fill:'url(#'+gradientId+')'});
   const grid=make('path',{class:'bvl-ig-graticule'});
   const continents=make('path',{class:'bvl-ig-land'});
   const borders=make('path',{class:'bvl-ig-borders'});
   const rim=make('path',{class:'bvl-ig-rim'});
   scene.append(defs,ocean,grid,continents,borders,rim);
   stage.replaceChildren(scene);
   const land=topo.merge(data,data.objects.countries.geometries);
   const lines=topo.mesh(data,data.objects.countries,(a,b)=>a!==b);
   const globe={type:'Sphere'},graticule=d3.geoGraticule10();
   const projection=d3.geoOrthographic().scale(216).translate([240,240]).clipAngle(90).precision(.65);
   const path=d3.geoPath(projection),media=global.matchMedia('(prefers-reduced-motion: reduce)');
   let spin=rotationPreference===null?!media.matches:rotationPreference&&!media.matches, yaw=home[0], pitch=home[1], pointer=null, dirty=true;
   let active=true,inView=true,last=0,lastDraw=0,resumeAt=0,frame=0,disposed=false;
   const listeners=[];
   const listen=(node,event,fn)=>{node.addEventListener(event,fn);listeners.push([node,event,fn])};
   function draw(){
     projection.rotate([yaw,pitch,0]);
     const outer=path(globe);
     ocean.setAttribute('d',outer);rim.setAttribute('d',outer);
     grid.setAttribute('d',path(graticule));continents.setAttribute('d',path(land));borders.setAttribute('d',path(lines));dirty=false;
   }
   function control(){
     toggle.setAttribute('aria-pressed',String(spin));toggle.textContent=spin?root.dataset.pause:root.dataset.play;
   }
   function hold(){resumeAt=performance.now()+3200;}
   function restore(){yaw=home[0];pitch=home[1];dirty=true;hold();draw();}
   function tick(now){
     frame=0;if(disposed||!active||!inView||document.hidden)return;
     const dt=last?Math.min(100,now-last):0;last=now;
     if(spin&&!pointer&&now>resumeAt&&dt>0){yaw=wrap(yaw+4*dt/1000);dirty=true;}
     // Keep autonomous projection updates bounded to ~25 FPS; drag remains responsive.
     if(dirty&&(pointer||!spin||now-lastDraw>=40)){draw();lastDraw=now;}
     if(spin||pointer)schedule();
   }
   function schedule(){if(!frame&&active&&inView&&!document.hidden&&!disposed)frame=requestAnimationFrame(tick);}
   function wake(){last=0;schedule();}
   function stop(){if(frame)cancelAnimationFrame(frame);frame=0;last=0;}
   listen(scene,'pointerdown',e=>{
     if(pointer||(e.button!==0&&e.pointerType!=='touch'))return;
     pointer={id:e.pointerId,x:e.clientX,y:e.clientY};
     scene.setPointerCapture(e.pointerId);
     scene.classList.add('bvl-ig-dragging');wake();
   });
   listen(scene,'pointermove',e=>{
     if(!pointer||e.pointerId!==pointer.id)return;
     const scale=480/Math.max(1,scene.getBoundingClientRect().width);
     yaw=wrap(yaw+(e.clientX-pointer.x)*scale*.24);
     pitch=clamp(pitch-(e.clientY-pointer.y)*scale*.24);
     pointer.x=e.clientX;pointer.y=e.clientY;dirty=true;schedule();
   });
   function end(e){
     if(!pointer||e.pointerId!==pointer.id)return;
     pointer=null;scene.classList.remove('bvl-ig-dragging');hold();schedule();
   }
   for(const evt of ['pointerup','pointercancel','lostpointercapture'])listen(scene,evt,end);
   listen(scene,'keydown',e=>{
     if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key))return;
     e.preventDefault();
     if(e.key==='Home'){restore();return;}
     if(e.key==='ArrowLeft')yaw=wrap(yaw-8);
     if(e.key==='ArrowRight')yaw=wrap(yaw+8);
     if(e.key==='ArrowUp')pitch=clamp(pitch+8);
     if(e.key==='ArrowDown')pitch=clamp(pitch-8);
     dirty=true;hold();draw();
   });
   listen(toggle,'click',()=>{spin=!spin;rotationPreference=spin;control();if(spin)wake();else stop();});
   listen(reset,'click',restore);
   const onMotion=e=>{if(e.matches){spin=false;rotationPreference=false;control();stop();}};
   media.addEventListener?.('change',onMotion);
   const watcher=typeof IntersectionObserver==='function'?new IntersectionObserver(entries=>{
     inView=entries[0]?.isIntersecting??true;if(inView)wake();else stop();
   }):null;
   watcher?.observe(root);
   listen(document,'visibilitychange',()=>{if(document.hidden)stop();else wake();});
   draw();control();root.hidden=false;root.closest('.bvn-feature')?.classList.add('bvl-ig-enhanced');schedule();
   return {
     setActive(next){active=next;root.hidden=!next;root.closest('.bvn-feature')?.classList.toggle('bvl-ig-enhanced',next);if(next)wake();else{pointer=null;scene.classList.remove('bvl-ig-dragging');stop();}},
     // Gradio morphs gr.HTML in place: the root can survive while the
     // stage, SVG or controls are replaced. A connected root alone is
     // insufficient evidence that this mounted widget is still usable.
     intact(){return root.querySelector('.bvl-ig-stage')===stage&&root.querySelector('[data-ig-toggle]')===toggle&&root.querySelector('[data-ig-reset]')===reset&&stage.contains(scene)&&localeKey()===mountedLocale;},
     state(){return {rotation:[yaw,pitch],rotating:spin,active};},
     destroy(){disposed=true;stop();watcher?.disconnect();media.removeEventListener?.('change',onMotion);for(const [node,event,fn] of listeners)node.removeEventListener(event,fn);root.closest('.bvn-feature')?.classList.remove('bvl-ig-enhanced');root.hidden=true;stage.replaceChildren();}
   };
 }
 const instances=new Map();let pending=false,started=false;
 function reconcile(){
   pending=false;
   const active=(document.documentElement.dataset.bvlView||'lab')==='lab';
   for(const [node,instance] of instances){if(!node.isConnected||!instance.intact()){instance.destroy();instances.delete(node);}}
   for(const node of document.querySelectorAll('[data-bvl-ig-root]')){
     if(!instances.has(node)&&active){
       try{const widget=mount(node);if(widget&&widget.intact())instances.set(node,widget);else{widget?.destroy();node.hidden=true;node.closest('.bvn-feature')?.classList.remove('bvl-ig-enhanced');}}catch(_){node.hidden=true;node.closest('.bvn-feature')?.classList.remove('bvl-ig-enhanced');}
     }
     const widget=instances.get(node);if(widget&&(widget.state().active!==active||node.hidden===active))widget.setActive(active);
   }
 }
 function queue(){if(!pending){pending=true;requestAnimationFrame(reconcile);}}
 function start(){
   if(started||!document.body)return;started=true;reconcile();
   new MutationObserver(queue).observe(document.body,{childList:true,subtree:true});
   new MutationObserver(queue).observe(document.documentElement,{attributes:true,attributeFilter:['data-bvl-view']});
 }
 global.BVLGlobe=Object.freeze({mount});
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})(globalThis);
