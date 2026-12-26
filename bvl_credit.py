"""Localized public credit; no external request is made until a visitor clicks."""
from html import escape
import json
NAME = "Çağdaş İNAL"
URL = "https://www.cagdasinal.com.tr/"
CREDIT = {
    "en": "Designed and developed by",
    "tr": "Tasarım ve geliştirme",
    "ko": "디자인 및 개발",
    "fr": "Conception et développement par",
    "zh": "设计与开发"
}

def credit_html(lang):
    label=escape(CREDIT.get(lang,CREDIT["en"]))
    name=f'<a href="{URL}" target="_blank" rel="noopener noreferrer">{NAME}</a>'
    return f'<div class="bvl-credit-line">© 2026 {name} · {label} {name}</div>'

def credit_js():
    # UI-only event enhancement; the normal Gradio HTML fallback remains if no native footer is found.
    # Static allowlisted content, never user data. No timer or DOM observer.
    data=json.dumps({k:credit_html(k) for k in CREDIT},ensure_ascii=False)
    return """(lang) => {
      const footer=document.querySelector('.gradio-container footer');
      if(!footer)return [];
      const content="""+data+""";
      let node=footer.querySelector(':scope > .bvl-native-credit');
      if(!node){node=document.createElement('div');node.className='bvl-native-credit';footer.appendChild(node);}
      node.innerHTML=content[lang]||content.en;
      document.documentElement.classList.add('bvl-credit-installed');
      return [];
    }"""
