/* One scoped click listener; no polling, observers or storage. */
(function(){
  if(window.BvlConsentInstalled)return;
  window.BvlConsentInstalled=true;
  const root=document.documentElement;
  const standalone=window===window.top;
  root?.classList?.add(standalone?"bvl-consent-standalone":"bvl-consent-embedded");
  let decided=false;
  const endpoint="https://bibliographic-verification-analytics.cagdasinal.workers.dev/event";
  document.addEventListener("click",async(event)=>{
    const target=event.target instanceof Element ? event.target : null;
    if(!target)return;
    const settings=target.closest("[data-bvl-privacy-settings]");
    if(settings && decided){
      const box=settings.closest(".bvl-privacy");
      if(!box)return;
      event.preventDefault();
      const reopened=box.classList.contains("bvl-privacy-reopened");
      box.classList.toggle("bvl-privacy-reopened",!reopened);
      box.open=!reopened;
      return;
    }
    const control=target.closest("[data-bvl-analytics-action]");
    if(!control)return;
    const box=control.closest(".bvl-privacy");
    if(!box)return;
    const action=control.dataset.bvlAnalyticsAction;
    if(!["accept","reject"].includes(action))return;
    control.disabled=true;
    try {
      if(action==="accept"){
        window.BiblioAnalytics.configure(endpoint);
        window.BiblioAnalytics.accept();
      } else {
        await window.BiblioAnalytics.reject();
      }
      const status=box.querySelector(".bvl-privacy-status");
      if(status)status.textContent=control.dataset.bvlAnalyticsStatus||"";
      decided=true;
      root?.classList?.add("bvl-consent-decided");
      box.classList?.remove("bvl-privacy-reopened");
      box.open=false;
    } finally {control.disabled=false;}
  });
})();
