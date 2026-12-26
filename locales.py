# Interface translations only; prompts and machine-readable labels stay fixed.
LANGUAGES = [
  [
    "🇬🇧 English",
    "en"
  ],
  [
    "🇹🇷 Türkçe",
    "tr"
  ],
  [
    "🇰🇷 한국어",
    "ko"
  ],
  [
    "🇫🇷 Français",
    "fr"
  ],
  [
    "🇨🇳 简体中文",
    "zh"
  ]
]
LANG_CODES = ["en", "tr", "ko", "fr", "zh"]
ROWS = [
  [
    "title",
    "Bibliographic Verification Lab",
    "Bibliyografik Doğrulama Laboratuvarı",
    "서지 정보 검증 연구실",
    "Laboratoire de vérification bibliographique",
    "书目验证实验室"
  ],
  [
    "intro",
    "Independent research demonstration. Compare open models on identical fictional catalogue records. No real records or human participant data; not a validated benchmark.",
    "Bağımsız araştırma demosu. Açık modelleri aynı kurmaca katalog kayıtlarında karşılaştırın. Gerçek kayıt veya katılımcı verisi içermez; doğrulanmış bir kıyaslama değildir.",
    "독립 연구 시연. 동일한 가상 목록 기록에서 공개 모델을 비교합니다. 실제 기록이나 참여자 데이터는 사용하지 않으며 검증된 벤치마크가 아닙니다.",
    "Démonstration de recherche indépendante. Comparez des modèles ouverts sur les mêmes notices fictives. Ni données réelles ni données de participants ; ce n’est pas un benchmark validé.",
    "独立研究演示。在相同的虚构目录记录上比较开放模型。不处理真实记录或参与者数据；并非经过验证的基准。"
  ],
  [
    "comparison",
    "Model comparison",
    "Model karşılaştırması",
    "모델 비교",
    "Comparaison des modèles",
    "模型比较"
  ],
  [
    "dataset",
    "Dataset & protocol",
    "Veri seti ve protokol",
    "데이터 세트 및 프로토콜",
    "Jeu de données et protocole",
    "数据集与协议"
  ],
  [
    "limits",
    "Limitations & reproducibility",
    "Sınırlamalar ve tekrarlanabilirlik",
    "한계 및 재현성",
    "Limites et reproductibilité",
    "局限与可复现性"
  ],
  [
    "how",
    "Models run sequentially; each completed result is saved. Failed runs are not scored as zero. No paid API or premium hardware. Completed results remain available when the display language changes. Please wait for the current run to finish before switching languages.",
    "Modeller sırayla çalışır; her tamamlanan sonuç kaydedilir. Başarısız çalıştırmalar sıfır puan sayılmaz. Ücretli API veya donanım yoktur. Tamamlanan sonuçlar arayüz dili değiştiğinde korunur. Lütfen dil değiştirmeden önce mevcut çalıştırmanın bitmesini bekleyin.",
    "모델은 순차적으로 실행되며 완료된 결과가 저장됩니다. 실패한 실행은 0점 처리하지 않습니다. 유료 API나 하드웨어는 사용하지 않습니다. 표시 언어를 변경해도 완료된 결과는 유지됩니다. 언어를 변경하기 전에 현재 실행이 끝날 때까지 기다려 주세요.",
    "Les modèles s’exécutent successivement ; chaque résultat est sauvegardé. Les échecs ne valent pas zéro. Aucun service payant. Les résultats terminés restent disponibles lorsque la langue d’affichage change. Veuillez attendre la fin de l’exécution avant de changer de langue.",
    "模型依次运行并保存每个结果。运行失败不计零分。不使用付费 API 或硬件。切换显示语言时，已完成的结果会保留。请等当前运行完成后再切换语言。"
  ],
  [
    "registry",
    "Open model registry",
    "Açık model listesi",
    "공개 모델 목록",
    "Registre des modèles ouverts",
    "开放模型列表"
  ],
  [
    "size",
    "Balanced cases per model (GPU quota dependent)",
    "Model başına dengeli vaka (GPU kotasına bağlı)",
    "모델별 균형 사례 수(GPU 할당량에 따라)",
    "Cas équilibrés par modèle (selon quota GPU)",
    "每个模型的均衡案例数（取决于 GPU 配额）"
  ],
  [
    "run",
    "Run sequential model evaluation",
    "Modelleri sırayla değerlendir",
    "모델 순차 평가 실행",
    "Lancer l’évaluation séquentielle",
    "运行模型顺序评估"
  ],
  [
    "empty",
    "No results yet. Run to obtain real model responses.",
    "Henüz sonuç yok. Gerçek yanıtlar için testi başlatın.",
    "아직 결과가 없습니다. 실제 응답을 얻으려면 실행하세요.",
    "Aucun résultat. Lancez le test pour obtenir les réponses réelles.",
    "暂无结果。运行测试以获取实际模型响应。"
  ],
  [
    "chart_empty",
    "Run to display model performance charts.",
    "Performans grafiklerini görmek için testi başlatın.",
    "실행하여 성능 그래프를 확인하세요.",
    "Lancez le test pour afficher les graphiques.",
    "运行测试以显示性能图表。"
  ],
  [
    "matrix",
    "Confusion matrices: reference versus prediction",
    "Hata matrisleri: referans ve tahmin",
    "혼동 행렬: 기준 정답과 예측",
    "Matrices de confusion : référence et prédiction",
    "混淆矩阵：参考标签与预测"
  ],
  [
    "csv",
    "Download case-level CSV",
    "Vaka sonuçlarını CSV indir",
    "사례별 CSV 다운로드",
    "Télécharger le CSV des cas",
    "下载案例 CSV"
  ],
  [
    "json",
    "Download metrics JSON",
    "Ölçümleri JSON indir",
    "지표 JSON 다운로드",
    "Télécharger le JSON des mesures",
    "下载指标 JSON"
  ],
  [
    "metrics",
    "Per-model metrics and failures",
    "Model bazında ölçümler ve hatalar",
    "모델별 지표 및 실패",
    "Mesures et échecs par modèle",
    "各模型指标与失败详情"
  ],
  [
    "rule",
    "Reference rule",
    "Referans kuralı",
    "기준 규칙",
    "Règle de référence",
    "参考规则"
  ],
  [
    "rule_explanation",
    "Compare title, year and pages. Any conflict takes priority; otherwise missing data requires review; otherwise match. The exact English prompt and fictional records below remain unchanged across interface languages.",
    "Başlık, yıl ve sayfa sayısını karşılaştırın. Herhangi bir çelişki önceliklidir; aksi halde eksik veri inceleme gerektirir; diğer durumlar eşleşmedir. Aşağıdaki İngilizce istem ve kurmaca kayıtlar arayüz diline göre değişmez.",
    "제목, 연도, 페이지를 비교합니다. 충돌이 우선이며, 충돌이 없고 정보가 누락되면 검토, 그 외에는 일치입니다. 아래 영어 프롬프트와 가상 기록은 언어 선택에 관계없이 동일합니다.",
    "Comparez titre, année et pages. Un conflit a priorité ; sinon, toute donnée manquante exige une vérification ; sinon, correspondance. Le prompt anglais exact et les notices fictives restent identiques.",
    "比较标题、年份和页数。冲突优先；无冲突但信息缺失则需复核；否则匹配。下方英文提示词与虚构记录在所有界面语言中保持不变。"
  ],
  [
    "scope",
    "Scope: three selected open models, identical prompts, greedy decoding, exact label parsing. Invalid outputs are counted separately; failed runs are not scored. No calibrated confidence, human performance or generalisation claims. GPU quotas apply. Future work: held-out data, pinned revisions, repeat runs, ethics review before human studies.",
    "Kapsam: seçilmiş üç açık model, aynı istem, açgözlü çözümleme ve tam etiket kontrolü. Geçersiz yanıtlar ayrı sayılır; başarısız çalışmalar puanlanmaz. Kalibre güven, insan performansı veya genelleme iddiası yoktur. GPU kotası geçerlidir. Gelecek: bağımsız test verisi, sabit sürümler, tekrar deneyleri ve insan çalışmaları öncesi etik inceleme.",
    "범위: 선정된 공개 모델 3개, 동일 프롬프트, 탐욕적 디코딩, 정확한 레이블 파싱. 잘못된 형식은 별도 집계하며 실패한 실행은 채점하지 않습니다. 보정된 신뢰도, 인간 성능 또는 일반화 주장은 없습니다. GPU 할당량이 적용됩니다. 향후 독립 테스트 데이터, 버전 고정, 반복 실행 및 인간 연구 전 윤리 검토가 필요합니다.",
    "Périmètre : trois modèles ouverts, prompts identiques, décodage glouton, analyse stricte des étiquettes. Les sorties invalides sont distinctes des échecs non notés. Aucune confiance calibrée, mesure humaine ni généralisation. Quotas GPU. À venir : données indépendantes, versions fixes, répétitions et examen éthique avant toute étude humaine.",
    "范围：三个选定的开放模型、相同提示词、贪心解码、严格标签解析。无效输出单独计数，失败运行不评分。不声称校准置信度、人类表现或泛化能力。受 GPU 配额限制。未来工作：独立测试集、固定版本、重复运行及人体研究前伦理审查。"
  ],
  [
    "startup",
    "Startup checks",
    "Başlangıç kontrolleri",
    "시작 검사",
    "Contrôles de démarrage",
    "启动检查"
  ],
  [
    "overview",
    "Model performance overview",
    "Model performans özeti",
    "모델 성능 개요",
    "Aperçu des performances",
    "模型性能概览"
  ],
  [
    "failed",
    "Run failed; not scored",
    "Çalıştırma başarısız; puanlanmadı",
    "실행 실패; 미채점",
    "Échec ; non noté",
    "运行失败；未评分"
  ],
  [
    "progress",
    "Processed",
    "İşlenen",
    "처리됨",
    "Traités",
    "已处理"
  ],
  [
    "complete",
    "Complete",
    "Tamamlandı",
    "완료",
    "Terminé",
    "已完成"
  ],
  [
    "failure",
    "Failed",
    "Başarısız",
    "실패",
    "Échec",
    "失败"
  ],
  [
    "choose",
    "Choose at least one model",
    "En az bir model seçin",
    "모델을 하나 이상 선택하세요",
    "Sélectionnez au moins un modèle",
    "至少选择一个模型"
  ],
  [
    "Model",
    "Model",
    "Model",
    "모델",
    "Modèle",
    "模型"
  ],
  [
    "Status",
    "Status",
    "Durum",
    "상태",
    "Statut",
    "状态"
  ],
  [
    "N",
    "N",
    "Vaka sayısı",
    "사례 수",
    "Nombre",
    "案例数"
  ],
  [
    "Correct",
    "Correct",
    "Doğru",
    "정답",
    "Correct",
    "正确"
  ],
  [
    "Accuracy",
    "Accuracy",
    "Doğruluk",
    "정확도",
    "Exactitude",
    "准确率"
  ],
  [
    "Macro F1",
    "Macro F1",
    "Makro F1",
    "매크로 F1",
    "F1 macro",
    "宏平均 F1"
  ],
  [
    "Missed conflicts",
    "Missed conflicts",
    "Kaçırılan çelişkiler",
    "놓친 충돌",
    "Conflits manqués",
    "漏检冲突"
  ],
  [
    "False conflict flags",
    "False conflict flags",
    "Yanlış çelişki uyarıları",
    "잘못된 충돌 경고",
    "Fausses alertes",
    "误报冲突"
  ],
  [
    "Missed reviews",
    "Missed reviews",
    "Kaçırılan incelemeler",
    "누락된 검토",
    "Vérifications manquées",
    "漏检复核"
  ],
  [
    "Invalid",
    "Invalid",
    "Geçersiz",
    "무효",
    "Invalide",
    "无效"
  ],
  [
    "Seconds",
    "Seconds",
    "Saniye",
    "초",
    "Secondes",
    "秒"
  ],
  [
    "ID",
    "ID",
    "Kimlik",
    "ID",
    "ID",
    "编号"
  ],
  [
    "Category",
    "Category",
    "Kategori",
    "범주",
    "Catégorie",
    "类别"
  ],
  [
    "Candidate",
    "Candidate",
    "Aday kayıt",
    "후보 기록",
    "Notice candidate",
    "候选记录"
  ],
  [
    "Evidence",
    "Evidence",
    "Kanıt",
    "증거",
    "Preuve",
    "证据"
  ],
  [
    "Reference",
    "Reference",
    "Referans",
    "기준",
    "Référence",
    "参考"
  ],
  [
    "Prediction",
    "Prediction",
    "Tahmin",
    "예측",
    "Prédiction",
    "预测"
  ],
  [
    "Raw model response",
    "Raw model response",
    "Ham model yanıtı",
    "원시 모델 응답",
    "Réponse brute",
    "原始模型响应"
  ],
  [
    "Outcome",
    "Outcome",
    "Sonuç",
    "결과",
    "Résultat",
    "结果"
  ],
  [
    "Incorrect",
    "Incorrect",
    "Yanlış",
    "오답",
    "Incorrect",
    "错误"
  ],
  [
    "MATCH",
    "MATCH",
    "Eşleşme",
    "일치",
    "Correspondance",
    "匹配"
  ],
  [
    "REVIEW",
    "REVIEW",
    "İnceleme",
    "검토",
    "À vérifier",
    "复核"
  ],
  [
    "CONFLICT",
    "CONFLICT",
    "Çelişki",
    "충돌",
    "Conflit",
    "冲突"
  ],
  [
    "INVALID",
    "INVALID",
    "Geçersiz",
    "무효",
    "Invalide",
    "无效"
  ]
]
TEXT = {code: {row[0]: row[i+1] for row in ROWS} for i, code in enumerate(LANG_CODES)}
def tr(key, lang="en"):
    return TEXT.get(lang, TEXT["en"]).get(key, key)
