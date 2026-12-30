(()=>{
  const c={canonical:"https://cagdasinal-bibliographic-verification-demo.hf.space/",description:"Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.",title:"Bibliographic Verification Lab"};
  const managed=new WeakSet();
  const up=(sel,tag,attrs)=>{
    const found=[...document.head.querySelectorAll(sel)];
    const el=found.shift()||document.createElement(tag);
    managed.add(el);
    for(const x of found){managed.add(x);x.remove();}
    for(const [k,v] of Object.entries(attrs))if(el.getAttribute(k)!==v)el.setAttribute(k,v);
    if(!el.isConnected)document.head.append(el);
  };
  function reconcile(){
    up('link[rel="canonical"]','link',{rel:'canonical',href:c.canonical});
    up('link[rel="ard"]','link',{rel:'ard',type:'application/json',href:c.canonical+'.well-known/ard.json'});
    up('meta[name="description"]','meta',{name:'description',content:c.description});
    for(const [k,v] of Object.entries({'og:title':c.title,'og:description':c.description,'og:url':c.canonical,'og:type':'website'}))up('meta[property="'+k+'"]','meta',{property:k,content:v});
    for(const [k,v] of Object.entries({'twitter:title':c.title,'twitter:description':c.description,'twitter:card':'summary'}))up('meta[name="'+k+'"]','meta',{name:k,content:v});
    for(const tag of document.head.querySelectorAll('meta[property="og:image"],meta[name="twitter:image"],meta[name="twitter:creator"]')){
      const v=tag.getAttribute('content')||'';
      if(v==='@Gradio'||v==='https://raw.githubusercontent.com/gradio-app/gradio/main/js/_website/src/lib/assets/img/header-image.jpg')tag.remove();
    }
  }
  reconcile();
  if(typeof MutationObserver==='undefined'||globalThis.BvlPublicCompatInstalled)return;
  globalThis.BvlPublicCompatInstalled=true;
  // Ignore stylesheet/title/text churn. Disconnect while applying our own
  // corrections so they cannot schedule another pass. A burst circuit
  // breaker yields to a competing framework rather than fighting forever.
  const metadata='link[rel="canonical"],link[rel="ard"],meta[name="description"],meta[property="og:title"],meta[property="og:description"],meta[property="og:url"],meta[property="og:type"],meta[property="og:image"],meta[name="twitter:title"],meta[name="twitter:description"],meta[name="twitter:card"],meta[name="twitter:image"],meta[name="twitter:creator"]';
  const relevant=el=>el.nodeType===1&&(managed.has(el)||el.matches(metadata));
  const headOptions={childList:true,subtree:true,attributes:true,attributeFilter:['href','rel','name','property','content']};
  let windowStart=performance.now(),runs=0;
  const headObserver=new MutationObserver(records=>{
    if(!records.some(r=>r.type==='attributes'?relevant(r.target):[...r.addedNodes,...r.removedNodes].some(relevant)))return;
    const now=performance.now();
    if(now-windowStart>1000){windowStart=now;runs=0;}
    headObserver.disconnect();
    if(++runs>24)return;
    try{reconcile();}finally{headObserver.observe(document.head,headOptions);}
  });
  headObserver.observe(document.head,headOptions);

  // Fix the known framework empty-state icons and redundant footer settings
  // decoration without overriding meaningful descendants or accessible names.
  const empty='div.empty.unpadded_box[aria-label="Empty value"]';
  const settings='footer[aria-label="Gradio footer navigation"] button.settings img[alt]';
  const headerId='huggingface-space-header';
  const avatar='img[src="https://huggingface.co/api/users/cagdasinal/avatar"],img[src="https://huggingface.co/api/organizations/cagdasinal/avatar"]';
  const query=empty+','+settings+',#'+headerId;
  let header=null,headerObserver=null,ownedLandmark=null;
  const interactive='a[href],button,input,select,textarea,[tabindex],[contenteditable],[role="button"],[role="link"]';
  const repairEmpty=el=>{
    if(el.hasAttribute('role')||!el.querySelector('.icon svg'))return;
    if(el.textContent.trim()||el.querySelector(interactive))return;
    el.setAttribute('role','img');
  };
  const named=el=>{
    if(!el)return true;
    if(el.textContent.trim()||(el.getAttribute('aria-label')||'').trim()||(el.getAttribute('title')||'').trim())return true;
    return (el.getAttribute('aria-labelledby')||'').split(/\s+/).filter(Boolean).some(id=>document.getElementById(id)?.textContent.trim());
  };
  const repairAvatar=img=>{
    if(!img.matches(avatar)||img.hasAttribute('alt'))return;
    // For the known decorative avatar beside the account name, empty alt
    // avoids repeating the name. If it becomes the only labelled link
    // content, retain the actual public account name instead.
    img.setAttribute('alt',named(img.closest('a,button'))?'':'cagdasinal');
  };
  const reconcileHeader=()=>{
    if(!header)return;
    if(!header.hasAttribute('role')||ownedLandmark===header){
      const otherBanner=[...document.querySelectorAll('header,[role="banner"]')].some(el=>el!==header&&!el.closest('article,aside,main,nav,section'));
      if(!otherBanner){
        if(header.getAttribute('role')!=='banner')header.setAttribute('role','banner');
        if(ownedLandmark===header&&header.getAttribute('aria-label')==='Hugging Face Space')header.removeAttribute('aria-label');
        ownedLandmark=header;
      }else if(header.querySelector('a[href]')){
        if(header.getAttribute('role')!=='navigation')header.setAttribute('role','navigation');
        if(!header.getAttribute('aria-label'))header.setAttribute('aria-label','Hugging Face Space');
        ownedLandmark=header;
      }else if(ownedLandmark===header){
        header.removeAttribute('role');if(header.getAttribute('aria-label')==='Hugging Face Space')header.removeAttribute('aria-label');ownedLandmark=null;
      }
    }
    for(const img of header.querySelectorAll(avatar))repairAvatar(img);
  };
  const watchHeader=()=>{
    const next=document.getElementById(headerId);
    if(next!==header){
      headerObserver?.disconnect();header=next;
      if(header){headerObserver=new MutationObserver(reconcileHeader);headerObserver.observe(header,{childList:true,subtree:true,attributes:true,attributeFilter:['src']});}
    }
    reconcileHeader();
  };
  const repair=el=>{
    if(el.matches(empty))repairEmpty(el);
    if(el.id===headerId)watchHeader();
    if(el.matches(settings)){
      const button=el.closest('button');
      const alt=(el.getAttribute('alt')||'').trim();
      if(button&&alt&&(button.textContent.trim()===alt||(button.getAttribute('aria-label')||'').trim()===alt))el.setAttribute('alt','');
    }
  };
  const inspect=root=>{
    if(root.nodeType!==1)return;
    if(root.matches(query))repair(root);
    for(const el of root.querySelectorAll(query))repair(el);
    // The framework may append the icon inside an already inserted node.
    const parent=root.closest(empty);
    if(parent)repairEmpty(parent);
  };
  const startBody=()=>{
    if(!document.body)return;
    inspect(document.body);watchHeader();
    const bodyObserver=new MutationObserver(records=>{
      let headerChanged=header!==null&&!header.isConnected;
      const hasBanner=node=>node.nodeType===1&&(node.matches('header,[role="banner"]')||node.querySelector('header,[role="banner"]'));
      for(const record of records){
        for(const node of record.addedNodes){inspect(node);if(hasBanner(node))headerChanged=true;}
        if([...record.removedNodes].some(hasBanner))headerChanged=true;
      }
      if(headerChanged)watchHeader();
    });
    bodyObserver.observe(document.body,{childList:true,subtree:true});
  };
  if(document.body)startBody();else document.addEventListener('DOMContentLoaded',startBody,{once:true});
})();
