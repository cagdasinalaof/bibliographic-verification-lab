"""Public, read-only model registry. No secrets, API requests or model inference."""
from dataclasses import dataclass
from pathlib import Path
import json
from benchmark_core import MODELS

SNAPSHOT = json.loads(Path(__file__).with_name("provider_catalog_data.json").read_text())
NVIDIA_SOURCE = "https://integrate.api.nvidia.com/v1/models"
NVIDIA_DOCS = "https://docs.api.nvidia.com/nim/reference/llm-apis"
CLOUDFLARE_DOCS = "https://developers.cloudflare.com/workers-ai/models/"
CLOUDFLARE_PRICING = "https://developers.cloudflare.com/workers-ai/platform/pricing/"
HF_DOCS = "https://huggingface.co/docs/inference-providers/en/tasks/chat-completion"

@dataclass(frozen=True)
class Model:
    provider: str
    model: str
    capability: str
    status: str
    runnable: bool = False
    paid_only: bool = False

    @property
    def key(self):
        return self.provider + ":" + self.model

def nvidia_entries():
    live = {x["id"]: x for x in SNAPSHOT["nvidia_live"]}
    documented = set(SNAPSHOT["nvidia_documented"])
    compatible_live_only = {
        "google/gemma-3-12b-it", "google/gemma-3-4b-it",
        "minimaxai/minimax-m3.1-flash", "moonshotai/kimi-k3.1-pro",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/nemotron-3.5-super-vl-120b-a12b", "poolside/laguna-xs-2.1",
        "qwen/qwen4-35b-a3b", "stepfun-ai/step-5-preview",
        "thinkingmachines/inkling-2-mini", "thinkingmachines/inkling-2-small",
    }
    for mid in sorted(live.keys() | documented):
        s = mid.lower()
        caps = live.get(mid, {})
        if "embed" in s or "nvclip" in s:
            capability = "embedding"
        elif "gliner" in s:
            capability = "PII extraction"
        elif any(k in s for k in ("guard", "content-safety", "jailbreak")):
            capability = "safety classifier"
        elif "translate" in s:
            capability = "translation"
        elif "decisions" in caps.get("supported_endpoints", []) or "/v1/decisions" in caps.get("supported_endpoints", []):
            capability = "specialised decisions API"
        elif "cosmos" in s or "video-detector" in s:
            capability = "video/physical perception"
        elif "ising" in s:
            capability = "calibration"
        elif "starcoder2" in s or "usdcode" in s or "codegemma" in s:
            capability = "specialised code completion; verify chat support"
        elif mid in documented or mid in compatible_live_only:
            capability = "text chat/reasoning"
            if caps.get("model_type") == "vlm" or "omni" in s or "super-vl" in s:
                capability = "multimodal chat (text only here)"
        else:
            capability = "unverified task"
        fits = capability.startswith(("text chat", "multimodal chat"))
        status = "listed" if mid in live else "documented_missing"
        if not fits:
            status = "incompatible"
        # Live catalogue listing is not proof of successful inference or free quota.
        yield Model("NVIDIA NIM",mid,capability,status,fits and mid in live)

CF_PAID = {
    "@cf/moonshotai/kimi-k2.6","@cf/moonshotai/kimi-k2.7-code",
    "@cf/zai-org/glm-5.2","@cf/zai-org/glm-5.3","@cf/zai-org/glm-5.3-flash",
    "@cf/deepseek-ai/deepseek-v4-flash-0731",
    "@cf/deepseek-ai/deepseek-v4.1-flash-1017","@cf/deepseek-ai/deepseek-v4.1-flash-1214",
    "@cf/deepseek-ai/deepseek-v4-pro-0813","@cf/thinkingmachines/inkling-2-small",
}
CF_GATED = {"@cf/swiss-ai/apertus-v1.5-8b","@cf/utter-project/eurollm-9b-it"}
CF_ADDITIONAL = CF_GATED | {
    "@cf/mistral/mistral-7b-instruct-v0.2-lora",
    "@cf/baai/bge-reranker-base-v2",
    "@cf/deepgram/aura-1","@cf/deepgram/aura-2-en","@cf/deepgram/aura-2-es",
    "@cf/deepgram/flux","@cf/deepgram/nova-3","@cf/openai/whisper",
    "@cf/openai/whisper-large-v3-turbo","@cf/pipecat-ai/smart-turn-v2",
    "@cf/black-forest-labs/flux-1-schnell","@cf/black-forest-labs/flux-2-dev",
    "@cf/black-forest-labs/flux-2-klein-4b","@cf/black-forest-labs/flux-2-klein-9b",
    "@cf/leonardo/lucid-origin","@cf/leonardo/phoenix-1.0","@cf/microsoft/resnet-50",
}
CF_RATES = SNAPSHOT["cloudflare_rates"]

def cloudflare_entries():
    for mid in sorted(set(SNAPSHOT["cloudflare_priced"]) | CF_ADDITIONAL):
        s = mid.lower()
        cap = "text chat/reasoning"
        if any(k in s for k in ("baai/", "embedding", "plamo-embedding")):
            cap = "embedding/reranking"
        elif "distilbert" in s or "llama-guard" in s:
            cap = "specialised classifier"
        elif "cloudflare/clef" in s or "cloudflare/clairic" in s:
            cap = "specialised decisions/extraction API"
        elif "m2m100" in s or "indictrans" in s:
            cap = "translation"
        elif any(k in s for k in ("deepgram", "whisper", "smart-turn", "phonellm")):
            cap = "audio/voice specialised"
        elif any(k in s for k in ("black-forest", "leonardo/", "resnet", "moondream")):
            cap = "image generation/perception"
        elif "vision" in s or "llama-4" in s or "gemma-4" in s or "mistral-small" in s or "qwen3.8" in s:
            cap = "multimodal chat (text only here)"
        fits=cap.startswith(("text chat", "multimodal chat"))
        paid=mid in CF_PAID
        known_rate=CF_RATES.get(mid, {})
        if not fits: status="incompatible"
        elif paid: status="paid_only"
        elif mid in CF_GATED: status="gated"
        elif not {"input","output"} <= known_rate.keys(): status="needs_rate"
        else: status="catalogue"
        # Free-quota estimates are supported only where both rates are known;
        # paid-only and gated entries are never executable in this release.
        yield Model("Cloudflare Workers AI",mid,cap,status,status=="catalogue",paid)

def hf_entries():
    # Exact example routes from official HF chat and Hub API docs.
    for mid in (
        "reflection/Beam-1.0-501B-A23B:baseten",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017:baseten",
        "deepseek-ai/DeepSeek-V4.1-Flash:together",
        "google/gemma-3-27b-it:deepinfra",
        "google/gemma-3-27b-it:nebius",
        "google/gemma-3-27b-it:parasail",
    ):
        yield Model("Hugging Face Inference Providers",mid,"text chat/reasoning","catalogue",True)

CATALOG = tuple(Model("Local Hugging Face",m,"text chat","local",True) for m in MODELS) + tuple(nvidia_entries()) + tuple(cloudflare_entries()) + tuple(hf_entries())
REGISTRY = {m.key:m for m in CATALOG}
assert len(REGISTRY)==len(CATALOG)

COPY={
"en":{"local":"Local GPU model","listed":"Listed 26 Dec 2026; access untested","documented_missing":"Documented, not in live snapshot","incompatible":"Out of scope / chat compatibility unverified","catalogue":"Catalogue/pricing listed; access untested","paid_only":"Paid-only — blocked","gated":"Access request required — blocked","needs_rate":"Unverified free-quota rates — blocked","config":"Protected operator gateway only; no unauthenticated remote calls","loaded":"Loaded locally","not_loaded":"Not loaded locally"},
"tr":{"local":"Yerel GPU modeli","listed":"26 Aralık 2026 listesinde; erişim test edilmedi","documented_missing":"Belgelenmiş, canlı listede yok","incompatible":"Kapsam dışı / sohbet uyumluluğu doğrulanmadı","catalogue":"Katalog/fiyat listesinde; erişim test edilmedi","paid_only":"Ücretli erişim gerekir — kapalı","gated":"Erişim başvurusu gerekir — kapalı","needs_rate":"Ücretsiz kota oranı doğrulanmadı — kapalı","config":"Yalnız korumalı operatör ağ geçidi; kimliksiz çağrı yok","loaded":"Yerelde yüklendi","not_loaded":"Yerelde yüklü değil"},
"ko":{"local":"로컬 GPU","listed":"2026-12-26 목록; 접근 미확인","documented_missing":"문서에 있으나 현재 목록에 없음","incompatible":"범위 밖 / 채팅 호환성 미확인","catalogue":"카탈로그/가격 목록; 접근 미확인","paid_only":"유료 전용 — 차단","gated":"접근 승인 필요 — 차단","needs_rate":"무료 할당량 요율 미확인 — 차단","config":"보호 운영자 게이트웨이 전용; 인증 없는 호출 금지","loaded":"로컬 로드됨","not_loaded":"로컬 미로드"},
"fr":{"local":"Modèle GPU local","listed":"Listé le 26/12/2026 ; accès non testé","documented_missing":"Documenté, absent du relevé actif","incompatible":"Hors périmètre / compatibilité non vérifiée","catalogue":"Catalogue/tarifs ; accès non testé","paid_only":"Payant uniquement — bloqué","gated":"Demande d’accès — bloqué","needs_rate":"Tarifs du quota non vérifiés — bloqué","config":"Passerelle opérateur protégée ; appels non authentifiés interdits","loaded":"Chargé localement","not_loaded":"Non chargé localement"},
"zh":{"local":"本地 GPU","listed":"2026-12-26 列出；访问未经测试","documented_missing":"文档列出，当前列表未列出","incompatible":"超出范围 / 聊天兼容性未验证","catalogue":"目录/价格列出；访问未经测试","paid_only":"仅付费 — 已阻止","gated":"需要访问申请 — 已阻止","needs_rate":"免费额度费率未验证 — 已阻止","config":"仅限受保护操作员网关；禁止未认证调用","loaded":"已在本地加载","not_loaded":"本地未加载"}
}

def public_rows(loaded=(), lang="en"):
    t=COPY.get(lang,COPY["en"])
    return [[m.provider,m.model,m.capability,t[m.status],t["loaded" if m.model in loaded else "not_loaded"] if m.provider=="Local Hugging Face" else t["config"]] for m in CATALOG]
