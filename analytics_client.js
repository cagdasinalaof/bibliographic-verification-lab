/* Optional analytics only. The separately developed consent modal invokes this API.
   No network, identifier, referrer processing or storage before accept. */
(function () {
  const MAX=1800;
  let endpoint=null, active=null, optedIn=false;
  function configure(url) {
    if(!url) return;
    const u=new URL(url);
    if(u.protocol!=='https:'||u.username||u.password||u.search||u.hash||u.pathname!=='/event') throw new Error('Invalid analytics endpoint');
    endpoint=u.href;
  }
  function emit(id,event,extra={}) {
    if(!endpoint) return Promise.resolve();
    return fetch(endpoint,{method:'POST',body:JSON.stringify({id,event,v:1,consent:true,...extra}),headers:{'Content-Type':'text/plain;charset=UTF-8'},credentials:'omit',referrerPolicy:'no-referrer',keepalive:true,cache:'no-store'}).catch(()=>undefined);
  }
  function accept(){
    if(optedIn||!endpoint) return;
    optedIn=true;
    let referrer='';
    try{const u=new URL(document.referrer);if(['http:','https:'].includes(u.protocol))referrer=u.origin;}catch{}
    const id=crypto.randomUUID();
    active={id,start:performance.now(),ended:false};
    active.started=emit(id,'start',{referrer});
  }
  function end(){
    if(!optedIn||!active||active.ended) return;
    active.ended=true;
    emit(active.id,'end',{seconds:Math.min(MAX,Math.max(0,Math.floor((performance.now()-active.start)/1000)))});
  }
  async function reject(){
    const prior=active;
    optedIn=false; active=null;
    // Delete existing current session if previously accepted. Never send when simply rejected initially.
    if(prior){await prior.started;await emit(prior.id,'revoke');}
  }
  window.addEventListener('pagehide',end);
  window.BiblioAnalytics=Object.freeze({configure,accept,reject});
})();
