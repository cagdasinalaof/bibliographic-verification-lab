/* A single delegated click listener; no polling, no observers, no local/session storage. */
(function(){
  if(window.BvlConsentInstalled)return;
  window.BvlConsentInstalled=true;
  const endpoint="https://bibliographic-verification-analytics.cagdasinal.workers.dev/event";
  document.addEventListener("click",async(event)=>{
    const control=event.target instanceof Element ? event.target.closest("[data-bvl-analytics-action]") : null;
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
      box.open=false;
    } finally {control.disabled=false;}
  });
})();
