"""Public response-form destinations; no response data is handled here."""
from typing import Literal

FormStatus = Literal["draft", "preview_closed", "open"]
FORM_URLS = {
    "en": "https://docs.google.com/forms/d/e/1FAIpQLSc9QrYh2UfejDnVeiBQkBONQQ_lDYCbDtDDQnWlZZN3NYxp-w/viewform",
    "tr": "https://docs.google.com/forms/d/e/1FAIpQLSflPvmTYRNdcYdyGjLMUjx4K01TD8f0I5UdcfHNIXiGwxPXAA/viewform",
    "ko": "https://docs.google.com/forms/d/e/1FAIpQLSdGxcIQez6X_0zCrgHdh7m40KYDpUltNkVOShK7p8fL3lbibA/viewform",
    "fr": "https://docs.google.com/forms/d/e/1FAIpQLScLlS-0jx2HjfRugeUzKvBK-Cz7jYSi-d9NFBy1HoduA_DERg/viewform",
    "zh": "https://docs.google.com/forms/d/e/1FAIpQLSdbKKTjb5JWfA1_BFsY9B5EyUKuUVtJDbqm-46wmGg-vh7zCQ/viewform",
}
# Individual language gates; change only after publication and privacy clearance.
FORM_STATUS = {lang: "open" for lang in FORM_URLS}  # All five responder forms verified open.

TEXT = {
    "en": {
        "draft": ("Request access — coming soon", "Access applications are not open yet. No personal data is collected."),
        "preview_closed": ("Preview access form — submissions closed", "The external Google Form is available for preview only. It is not accepting responses."),
        "open": ("Request access", "The external Google Form opens separately. Responses are private to the project owner. Access is not automatic and is subject to individual review; participation in future research is optional."),
    },
    "tr": {
        "draft": ("Erişim başvurusu — yakında", "Erişim başvuruları henüz açık değil. Kişisel veri toplanmaz."),
        "preview_closed": ("Erişim formu ön izlemesi — başvurular kapalı", "Haricî Google Formu yalnızca ön izleme için açıktır. Yanıt kabul edilmemektedir."),
        "open": ("Erişim başvurusu", "Haricî Google Formu ayrı açılır. Yanıtları yalnızca proje sahibi görebilir. Erişim otomatik değildir; bireysel incelemeye tabidir. Gelecekteki araştırmalara katılım isteğe bağlıdır."),
    },
    "ko": {
        "draft": ("접근 신청 — 준비 중", "아직 신청을 받지 않습니다. 개인정보를 수집하지 않습니다."),
        "preview_closed": ("접근 신청서 미리보기 — 접수 마감", "외부 Google 설문지는 미리보기용이며 응답을 받지 않습니다."),
        "open": ("접근 신청", "외부 Google 설문지가 별도로 열립니다. 응답은 프로젝트 소유자만 열람할 수 있습니다. 접근 권한은 자동으로 부여되지 않으며 개별 검토 후 결정됩니다. 향후 연구 참여는 선택 사항입니다."),
    },
    "fr": {
        "draft": ("Demander un accès — bientôt", "Les demandes ne sont pas encore ouvertes. Aucune donnée personnelle n’est collectée."),
        "preview_closed": ("Aperçu du formulaire — demandes fermées", "Le formulaire Google externe est accessible en aperçu uniquement. Il n’accepte pas de réponses."),
        "open": ("Demander un accès", "Le formulaire Google externe s’ouvre séparément. Seul le responsable du projet peut consulter les réponses. L’accès n’est pas automatique et reste soumis à un examen individuel ; la participation à de futures recherches est facultative."),
    },
    "zh": {
        "draft": ("申请访问 — 即将开放", "访问申请尚未开放。不收集个人数据。"),
        "preview_closed": ("预览访问申请表 — 暂停提交", "外部 Google 表单仅供预览，目前不接受答复。"),
        "open": ("申请访问", "外部 Google 表单将在单独页面打开。仅项目负责人可以查看答复。访问权限不会自动授予，须经单独审核；是否参与未来研究完全自愿。"),
    },
}


def access_form(lang: str) -> tuple[str, str, str | None]:
    """Return status-specific label, notice and link. Draft/unknown status fails closed."""
    lang = lang if lang in FORM_URLS else "en"
    state = FORM_STATUS.get(lang, "draft")
    if state not in ("preview_closed", "open"):
        state = "draft"
    label, notice = TEXT[lang][state]
    return label, notice, FORM_URLS[lang] if state != "draft" else None
