(()=>{
  const c={canonical:"https://cagdasinal-bibliographic-verification-demo.hf.space/",description:"Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.",title:"Bibliographic Verification Lab"};
  const up=(sel,tag,attrs)=>{
    const found=[...document.head.querySelectorAll(sel)];
    const el=found.shift()||document.createElement(tag);
    for(const x of found)x.remove();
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
  // Gradio can append head elements after the supported head callback. Keep
  // one public canonical even following a late framework render. Attribute
  // assignments are conditional so observer callbacks cannot self-loop.
  if(typeof MutationObserver==='undefined'||globalThis.BvlPublicCompatInstalled)return;
  globalThis.BvlPublicCompatInstalled=true;
  const headObserver=new MutationObserver(reconcile);
  headObserver.observe(document.head,{childList:true,subtree:true,attributes:true,attributeFilter:['href','rel','name','property','content']});
  // Correct narrowly identified framework markup, only where its native
  // semantics are absent: the empty-state icon, HF header and decoration.
  const query='div.empty.unpadded_box[aria-label="Empty value"],#huggingface-space-header,#huggingface-space-header img[src="https://huggingface.co/api/users/cagdasinal/avatar"],footer[aria-label="Gradio footer navigation"] img[alt="Settings"]';
  const repair=(el)=>{
    if(el.matches('div.empty.unpadded_box[aria-label="Empty value"]')&&!el.hasAttribute('role')){
      if(el.querySelector('.icon svg'))el.setAttribute('role','img');
    }
    if(el.id==='huggingface-space-header'&&!el.hasAttribute('role'))el.setAttribute('role','banner');
    if(el.matches('#huggingface-space-header img[src="https://huggingface.co/api/users/cagdasinal/avatar"]')&&!el.hasAttribute('alt'))el.setAttribute('alt','');
    if(el.matches('footer[aria-label="Gradio footer navigation"] img[alt="Settings"]')){
      const button=el.closest('button');
      if(button&&(button.textContent.trim()==='Settings'||button.getAttribute('aria-label')==='Settings'))el.setAttribute('alt','');
    }
  };
  const inspect=(root)=>{
    if(root.nodeType!==1)return;
    if(root.matches(query))repair(root);
    for(const el of root.querySelectorAll(query))repair(el);
  };
  const bodyObserver=new MutationObserver(records=>{
    for(const record of records)for(const node of record.addedNodes)inspect(node);
  });
  bodyObserver.observe(document.documentElement,{childList:true,subtree:true});
  inspect(document.documentElement);
})();
