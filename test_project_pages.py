"""Offline rendering tests. Import no GPU or Gradio code."""
import ast
import json
import re
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LANGS=("en","tr","ko","fr","zh")
NAMES={"PROJECT_PAGES","PROJECT_LOCK","ARCHIVED_RUNS","ARCHIVED_CASES","ARCHIVED_REPEAT",
       "DATASET_COPY","DATASET_STORAGE_COPY","DATASET_FIELDS","PROTOCOL_COPY","BVL_MINDMAP_HTML","METRIC_GLOSSARY_COPY","PUBLIC_BUDGET_COPY","PUBLIC_BUDGET_BREAKDOWN_CENTS","PUBLIC_BUDGET_BREAKDOWN_COPY","PUBLIC_INFOGRAPHIC_COPY","PUBLIC_INFOGRAPHIC_SECONDARY_COPY","PUBLIC_QUALITY_COPY","PUBLIC_QUALITY_LINKS","AUTHOR_MOTIVATION_COPY"}
FUNCTIONS={"dataset_manager_html","project_pages_html","project_pages_js","public_budget_html","public_budget_breakdown_html","public_globe_motion_html","public_infographic_html","public_quality_html","public_author_motivation_html"}


class ProjectPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree=ast.parse((ROOT/"app.py").read_text(encoding="utf-8"))
        nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id in NAMES for t in n.targets)) or
            (isinstance(n,ast.FunctionDef) and n.name in FUNCTIONS)]
        cls.ns={"__file__":str(ROOT/"app.py"),"json":json,"logo_masthead":lambda:'<div class="masthead">Laboratory</div>'}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"app.py","exec"),cls.ns)

    def test_five_languages_share_navigation_and_keep_member_payload_out_of_header(self):
        render=self.ns["project_pages_html"]
        for lang in LANGS:
            with self.subTest(lang=lang):
                header=render(lang,None,"header")
                self.assertEqual(header,render(lang,"member-fixture","header"))
                self.assertEqual(re.findall(r'data-project-page="([^"]+)',header),
                                 ["lab","about","results","dataset","protocol","support"])
                self.assertNotIn("data-member-archive=",header)
                self.assertNotIn("data-member-view=",header)
                full=render(lang,None,"all")
                self.assertIn(header,full)
                self.assertIn('id="bvl-scroll-top"',full)

    def test_guest_member_rendering_is_server_side_gated(self):
        render=self.ns["project_pages_html"]
        for lang in LANGS:
            with self.subTest(lang=lang):
                guest=render(lang,None,"content")
                member=render(lang,"member-fixture","content")
                for key in ("data-member-archive=","data-member-view=","data-ds-action="):
                    self.assertNotIn(key,guest)
                    self.assertIn(key,member)
                self.assertNotIn("member-fixture",guest)
                self.assertIn("member-fixture",member)
                # The conceptual graph is public, independent of member state.
                graph=self.ns["BVL_MINDMAP_HTML"][lang]
                self.assertIn(graph, re.sub(r'<button type="button" id="bvl-map-pause" aria-pressed="false">[^<]+</button>', "", guest))
                self.assertEqual(guest.count('id="bvl-map-pause"'), 1)
                self.assertIn(graph, re.sub(r'<button type="button" id="bvl-map-pause" aria-pressed="false">[^<]+</button>', "", member))
                self.assertEqual(graph.count('xmlns="http://www.w3.org/2000/svg"'),1)
                self.assertEqual(graph.count('href="https://www.cagdasinal.com.tr/"'),1)
                self.assertIn('target="_blank" rel="noopener noreferrer"',graph)
                # Static SVG namespace is not fetched; the sole authorised link
                # is the project owner's designer-credit page, activated by click.
                safe_graph=graph.replace('xmlns="http://www.w3.org/2000/svg"','').replace('href="https://www.cagdasinal.com.tr/"','')
                self.assertNotRegex(safe_graph,r"<(?:script|iframe|img|link)\b|https?://|\bon[a-z]+\s*=")
                for section in ("about","results","dataset","protocol","support"):
                    self.assertIn('id="bvl-'+section+'-page"',guest)
                    self.assertIn('id="bvl-'+section+'-page"',member)

    def test_public_support_contribution_and_neutral_status(self):
        for lang in LANGS:
            guest=self.ns["project_pages_html"](lang,None,"content")
            self.assertIn('id="bvl-support-page"', guest)
            self.assertEqual(guest.count('id="bvl-support-title"'),1)
            self.assertIn({'en':'US$3,000','tr':'3.000 ABD doları','ko':'3,000달러','fr':'3 000 USD','zh':'3,000 美元'}[lang],guest)
            self.assertIn({'en':'US$122,800.01','tr':'122.800,01 ABD doları','ko':'122,800.01달러','fr':'122 800,01 USD','zh':'122,800.01 美元'}[lang],guest)
            self.assertIn('bvl-support-programme-budget',guest)
            self.assertIn('150',guest)
            self.assertIn('bvl-support-status-label',guest)
            self.assertEqual(guest.count('class="bvl-support-provider"'),81)
            self.assertIn('xAI',guest)
            self.assertIn('Command R7B',guest)
            self.assertIn('Lightcone Commons',guest)
            self.assertIn('DigitalOcean',guest)
            self.assertIn('https://github.com/cagdasinalaof/bibliographic-verification-lab/discussions',guest)
            self.assertNotIn('data-member-archive=',guest)

    def test_support_groups_are_native_collapsed_disclosures(self):
        from html.parser import HTMLParser
        from collections import Counter
        class Groups(HTMLParser):
            def __init__(self):
                super().__init__();self.stack=[];self.groups={};self.current=None;self.counts=Counter()
            def handle_starttag(self,tag,attrs):
                d=dict(attrs)
                if tag=="details":
                    code=d.get("data-support-group")
                    self.stack.append(code)
                    if code is not None:
                        self.current=code;self.groups[code]=d
                if tag=="article" and "bvl-support-provider" in d.get("class","").split():
                    self.counts[self.current]+=1
            def handle_endtag(self,tag):
                if tag=="details" and self.stack:
                    if self.stack.pop() is not None:self.current=None
        for lang in LANGS:
            guest=self.ns["project_pages_html"](lang,None,"content")
            parsed=Groups();parsed.feed(guest)
            expected={"0":6,"1":3,"2":1,"3":1,"4":2,"9":58,"11":1,"5":1,"8":1,"10":1,"6":5,"7":1}
            self.assertEqual(dict(parsed.counts),expected)
            self.assertEqual(list(parsed.groups),list(expected))
            self.assertTrue(all("open" not in a for a in parsed.groups.values()))
            self.assertEqual(guest.count('class="bvl-support-group-title"'),12)
            self.assertEqual(guest.count('class="bvl-support-group-count"'),12)
            self.assertEqual(sum(parsed.counts.values()),81)
            self.assertIn('class="bvl-support-group-hint"',guest)
            self.assertIn('class="bvl-support-overview"',guest)
            self.assertIn('class="bvl-support-cta"',guest)

    def test_support_copy_and_authentic_brand_assets(self):
        import base64
        import hashlib
        from xml.etree import ElementTree
        tree=ast.parse((ROOT/"app.py").read_text(encoding="utf-8"))
        assignments={t.id:n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
        providers=ast.literal_eval(assignments["support_providers"])
        digest=hashlib.sha256(json.dumps(providers,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        self.assertEqual(digest,"65ba94d88308212fe784aa3987a3f3c1919a944600b8f13b1340bc0d1e1b9076")
        marks=ast.literal_eval(assignments["support_brand_assets"])
        self.assertEqual(set(marks),{"Runpod","OpenRouter","Together AI","Cohere","DeepInfra","FriendliAI","WRITER"})
        for mark in marks.values():
            self.assertTrue(mark.startswith("data:image/svg+xml;base64,"))
            svg=base64.b64decode(mark.split(",",1)[1],validate=True)
            root=ElementTree.fromstring(svg)
            self.assertTrue(root.tag.endswith("}svg"))
            self.assertFalse(any(e.tag.split("}")[-1].lower() in {"script","foreignobject","iframe","embed"} for e in root.iter()))
        for lang in LANGS:
            guest=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(guest.count("bvl-support-brand-logo"),7)
            self.assertEqual(guest.count("bvl-support-brand-text"),74)
            self.assertEqual(guest.count('class="bvl-support-illustration"'),74)
            self.assertEqual(guest.count('class="bvl-support-illustration-legend"'),1)
            self.assertIn("https://www.runpod.io/brandkit",guest)
            self.assertNotIn("data-member-view=",guest)
            self.assertNotIn("data-member-archive=",guest)
        tr=self.ns["project_pages_html"]("tr",None,"content")
        self.assertIn("Henüz dışarıdan destek alınmadı.",tr)
        self.assertIn("Herkese açık ücretsiz kullanım kotaları, projeye özel sponsorluk olarak değerlendirilmemelidir.",tr)
        self.assertIn("Talep gönderildi. Henüz yanıt alınamamıştır.",tr)
        self.assertNotIn("Doğrulanmış dış destek",tr)
        self.assertIn("Reddedilen Başvurular",tr)
        self.assertIn("Destek talebimiz reddedildi",tr)
        self.assertIn("Reddetme gerekçesi:",tr)
        self.assertIn("Bu, bir kişinin verdiği hibe kararı değildir.",tr)
        self.assertIn("Fon sayfası ve sözleşme aşamasındayız. Bu, hibeyi kazandığımız veya ödeme aldığımız anlamına gelmez.",tr)
        en=self.ns["project_pages_html"]("en",None,"content")
        self.assertIn("We are at the fundraising page and agreement stage. This does not mean that we have been awarded a grant or received any payment.",en)

    def test_public_versioned_glossary_and_historical_scope(self):
        from html import escape
        render=self.ns["project_pages_html"]
        for lang in LANGS:
            title,note,terms=self.ns["METRIC_GLOSSARY_COPY"][lang]
            guest=render(lang,None,"content")
            self.assertEqual(guest.count('id="bvl-metrics-glossary"'),1)
            self.assertEqual(guest.count('id="bvl-glossary-title"'),1)
            self.assertIn(escape(title,quote=True),guest)
            self.assertEqual(len(terms),9)
            self.assertEqual(sum(term.startswith("DEFER") for term, _ in terms),1)
            self.assertEqual(guest.count('id="bvl-archive-coverage-note"'),1)
            self.assertIn('href="https://huggingface.co/datasets/cagdasinal/bibliographic-verification-smoke-test-aggregates"', guest)
            self.assertEqual(len(self.ns["ARCHIVED_RUNS"]),5)
            for term,definition in terms:
                self.assertIn("<dt>"+escape(term,quote=True)+"</dt>",guest)
                self.assertIn("<dd>"+escape(definition,quote=True)+"</dd>",guest)
            self.assertEqual(guest.count(escape(note,quote=True)),2)
            self.assertNotIn("data-member-archive=",guest)
            self.assertNotIn("data-member-view=",guest)

    def test_shared_budget_counters_separate_allocation_and_external_funding(self):
        from html import escape
        fields=self.ns["PUBLIC_BUDGET_COPY"]
        for lang in LANGS:
            data=fields[lang]
            banner=self.ns["public_budget_html"](lang)
            self.assertEqual(banner.count('id="bvl-budget-counter"'),1)
            self.assertIn('href="https://www.cagdasinal.com.tr/"',banner)
            for field in data[:7]:self.assertIn(escape(field,quote=True),banner)
            self.assertIn('class="bvl-budget-target"',banner)
            self.assertIn('class="bvl-budget-founder"',banner)
            self.assertIn('class="bvl-budget-external"',banner)
            content=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(content.count('id="bvl-about-budget"'),1)
            self.assertNotIn('id="bvl-budget-counter"',content)
            self.assertIn(escape(data[9],quote=True),content)
            self.assertIn(escape(data[10],quote=True),content)
            self.assertIn(escape(data[11],quote=True),content)
            self.assertIn(escape(data[12],quote=True),content)
            self.assertIn(escape(data[8],quote=True),content)
        tr_banner=self.ns["public_budget_html"]("tr")
        self.assertIn("Araştırmamız için hedeflediğimiz toplam bütçe yaklaşık 120.000 ABD dolarıdır. Şu ana kadar kendi kaynaklarımızdan 3.000 ABD doları ayırdık.",tr_banner)
        self.assertIn("Henüz dış destek almadık",tr_banner)
        source=(ROOT/"app.py").read_text(encoding="utf8")
        # Initial render must contain the genuine budget exactly once; later
        # language changes reuse that same renderer, never an extra copy.
        tree=ast.parse(source)
        renderer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="shared_banner_values")
        returns=[n for n in ast.walk(renderer) if isinstance(n,ast.Return)]
        self.assertEqual(len(returns),1)
        self.assertEqual(ast.unparse(returns[0].value),"(consent_html(lang), banner + public_budget_html(lang), bvl_hero(lang))")
        self.assertEqual(source.count('shared_banner_values("en")'),1)
        self.assertEqual(source.count('gr.HTML(initial_banner,elem_classes=["bvl-shell"])'),1)
        self.assertEqual(source.count('language.change(shared_banner_values,inputs=language,outputs=[privacy_view,banner_view,hero_view]'),1)

    def test_current_support_status_is_specific_not_an_award(self):
        from html import escape
        import ast
        tree=ast.parse((ROOT/"app.py").read_text(encoding="utf8"))
        reasons=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="support_provider_reasons")
        expected={
          "Moonshot AI": {
            "en": "On 29 December 2026, Kimi confirmed that complimentary API credits, free research quotas and dedicated sponsorship for independent researchers are not currently offered. No project credits were awarded; no paid service was accepted.",
            "tr": "29 Aralık 2026 tarihinde Kimi, bağımsız araştırmacılara şu anda ücretsiz API kredisi, araştırma kotası veya özel sponsorluk sunmadığını bildirdi. Projeye kredi tahsis edilmedi; ücretli hizmet kabul edilmedi.",
            "ko": "2026년 12월 29일 Kimi는 현재 독립 연구자를 위한 무료 API 크레딧, 연구 사용량 또는 별도 후원 프로그램을 제공하지 않는다고 확인했습니다. 프로젝트 크레딧은 지급되지 않았으며 유료 서비스도 수락하지 않았습니다.",
            "fr": "Le 29 décembre 2026, Kimi a confirmé ne proposer actuellement aucun crédit API gratuit, quota de recherche gratuit ni programme de soutien dédié aux chercheurs indépendants. Aucun crédit n’a été attribué au projet et aucun service payant n’a été accepté.",
            "zh": "2026年12月29日，Kimi 确认目前不向独立研究人员提供免费 API 额度、免费研究配额或专门赞助。本项目未获额度，也未接受付费服务。"
          },
          "ModelBest / OpenBMB": {
            "en": "On 28 December 2026, the MiniCPM Spark Initiative Academic Research Track confirmed that the project passed preliminary review. The academic scholarship decision is not final. Separate MiniCPM API credit registration is blocked by a mainland China mobile-number requirement; an alternative verification route has been requested. No API credits have been allocated or accessed.",
            "tr": "28 Aralık 2026 tarihinde MiniCPM Spark Initiative Akademik Araştırma Programı, projenin ön değerlendirmeyi geçtiğini doğruladı. Akademik burs kararı henüz kesinleşmedi. Ayrı MiniCPM API kredisi kaydı Çin ana karasına ait cep telefonu numarası şartı nedeniyle tamamlanamadı; alternatif doğrulama yolu talep edildi. API kredisi tahsis edilmedi veya kullanılmadı.",
            "ko": "2026년 12월 28일 MiniCPM Spark Initiative 학술 연구 트랙에서 본 프로젝트의 예비 심사 통과를 확인했습니다. 학술 장학금 결정은 아직 최종 확정되지 않았습니다. 별도의 MiniCPM API 크레딧 등록은 중국 본토 휴대전화 번호 요건으로 완료되지 않아 대체 인증 방법을 요청했습니다. API 크레딧은 아직 배정되거나 사용되지 않았습니다.",
            "fr": "Le 28 décembre 2026, le volet recherche académique de l’initiative MiniCPM Spark a confirmé que le projet avait franchi la présélection. La décision finale relative à la bourse académique n’a pas encore été prise. L’inscription distincte aux crédits API MiniCPM est bloquée par l’exigence d’un numéro de téléphone mobile de Chine continentale ; une autre méthode de vérification a été demandée. Aucun crédit API n’a été attribué ni utilisé.",
            "zh": "2026年12月28日，MiniCPM 火种计划学术研究赛道确认本项目已通过初审。学术奖学金尚未最终确定。单独申请 MiniCPM API 额度时，因需中国大陆手机号码而无法完成注册，已请求其他验证方式。尚未分配或使用 API 额度。"
          },
          "ModelScope": {
            "en": "Following the MiniCPM preliminary review, this project is eligible to request up to 10,000 ModelScope credits, valid for three months from activation. The account profile and email verification are complete; resource registration is pending. No programme credits have been received or activated. Ordinary account rewards are not project-specific support.",
            "tr": "MiniCPM ön değerlendirmesi sonrasında proje, etkinleştirme tarihinden itibaren üç ay geçerli en fazla 10.000 ModelScope kredisi talep edebiliyor. Hesap profili ve e-posta doğrulaması tamamlandı; kaynak kaydı bekliyor. Programa ait kredi alınmadı veya etkinleştirilmedi. Genel hesap ödülleri projeye özel destek değildir.",
            "ko": "MiniCPM 예비 심사 후 본 프로젝트는 활성화일부터 3개월간 유효한 최대 10,000 ModelScope 크레딧을 신청할 수 있습니다. 계정 프로필과 이메일 인증은 완료했으며 리소스 등록은 대기 중입니다. 프로그램 크레딧은 아직 수령하거나 활성화하지 않았습니다. 일반 계정 보상은 프로젝트 전용 지원이 아닙니다.",
            "fr": "À la suite de la présélection MiniCPM, le projet peut demander jusqu’à 10 000 crédits ModelScope, valables trois mois à compter de leur activation. Le profil du compte et la vérification de l’adresse électronique sont achevés ; l’enregistrement des ressources est en attente. Aucun crédit du programme n’a été reçu ni activé. Les récompenses ordinaires du compte ne constituent pas un soutien spécifique au projet.",
            "zh": "通过 MiniCPM 初审后，本项目可申请最多 10,000 魔搭魔粒，有效期自激活起三个月。账户资料已完善，邮箱已验证；资源登记尚未完成。计划提供的魔粒尚未收到或激活。普通账户奖励不属于项目专属资助。"
          },
          "AMD Developer Cloud": {
            "en": "The global AMD AI Developer Program profile and ROCm training registration are complete; 100 profile points were earned. A general US$100 cloud-credit offer is available to eligible members but has not been activated. It is not a confirmed project grant. The separate China-region developer ID has not been verified.",
            "tr": "AMD AI Developer Program küresel hesap profili ve ROCm eğitim kaydı tamamlandı; 100 profil puanı kazanıldı. Uygun üyelere yönelik genel 100 ABD dolarlık bulut kredisi teklifi mevcut, ancak etkinleştirilmedi. Bu, doğrulanmış bir proje hibesi değildir. Çin bölgesine ait ayrı geliştirici kimliği doğrulanmadı.",
            "ko": "글로벌 AMD AI Developer Program 프로필과 ROCm 교육 등록을 완료하고 프로필 포인트 100점을 획득했습니다. 자격 있는 회원에게 제공되는 일반 100달러 클라우드 크레딧은 아직 활성화하지 않았습니다. 프로젝트 보조금이 확정된 것은 아닙니다. 중국 지역 별도 개발자 ID는 확인되지 않았습니다.",
            "fr": "Le profil du programme mondial AMD AI Developer Program et l’inscription à la formation ROCm sont complétés ; 100 points de profil ont été obtenus. Une offre générale de 100 USD de crédits cloud est disponible pour les membres éligibles, mais n’a pas été activée. Il ne s’agit pas d’une subvention confirmée pour le projet. L’identifiant développeur distinct pour la région Chine n’a pas été vérifié.",
            "zh": "AMD AI Developer Program 全球账户资料与 ROCm 培训报名已完成，获得 100 个个人资料积分。符合条件的会员可获得通用 100 美元云额度，但尚未激活。这并非已确认的项目资助。中国地区单独的开发者 ID 尚未核实。"
          },
          "Groq": {
            "en": "On 28 December 2026, Groq stated that its shared infrastructure was at capacity and additional complimentary research allocation was not available. It indicated that reserved enterprise capacity starts at US$176,000 annually; this is a separate enterprise commitment, not a BVL cost estimate, award or accepted paid service. Groq indicated it could notify us when more capacity becomes available. No additional research credits were awarded.",
            "tr": "28 Aralık 2026 tarihinde Groq, ortak altyapısının tam kapasitede olduğunu ve ek ücretsiz araştırma tahsisinin mümkün olmadığını bildirdi. Ayrılmış kurumsal kapasitenin yıllık 176.000 ABD dolarından başladığını belirtti; bu ayrı bir kurumsal taahhüttür, BVL maliyet tahmini, hibe veya kabul edilmiş ücretli hizmet değildir. Kapasite açıldığında bildirim yapabileceğini iletti. Ek araştırma kredisi verilmedi.",
            "ko": "2026년 12월 28일 Groq는 공유 인프라가 최대 용량에 도달해 추가 무료 연구 할당이 불가능하다고 안내했습니다. 전용 기업용 예약 용량은 연간 176,000달러부터 시작한다고 설명했으며, 이는 별개의 기업용 계약으로 BVL의 비용 추정, 지원금 또는 수락한 유료 서비스가 아닙니다. 추가 용량이 확보되면 알릴 수 있다고 안내했습니다. 추가 연구 크레딧은 지급되지 않았습니다.",
            "fr": "Le 28 décembre 2026, Groq a indiqué que son infrastructure mutualisée avait atteint sa capacité maximale et qu’aucune allocation de recherche gratuite supplémentaire n’était disponible. La capacité réservée aux entreprises correspond à un engagement distinct à partir de 176 000 USD par an ; il ne s’agit ni d’une estimation du coût du BVL, ni d’une subvention, ni d’un service payant accepté. Groq a indiqué pouvoir nous informer lorsque de nouvelles capacités seraient disponibles. Aucun crédit de recherche supplémentaire n’a été accordé.",
            "zh": "2026年12月28日，Groq 表示其共享基础设施已达到容量上限，暂时无法提供额外免费研究额度。专属企业预留容量的独立年度承诺从176,000美元起，这并非 BVL 项目成本估算、资助或已接受的付费服务。Groq 表示可在容量增加后通知我们。本次未获额外研究额度。"
          },
          "Cerebras": {
            "en": "On 28 December 2026, support explained that no initiative matching our complimentary research-access request was currently available. No credits were allocated through this enquiry.",
            "tr": "28 Aralık 2026 tarihinde destek ekibi, ücretsiz araştırma erişimi talebimize uygun bir girişimin şu anda mevcut olmadığını bildirdi. Bu başvuru üzerinden kredi tahsis edilmedi.",
            "ko": "2026년 12월 28일 지원팀은 무상 연구 접근 요청에 해당하는 지원 사업이 현재 없다고 안내했습니다. 이 문의를 통해 크레딧은 배정되지 않았습니다.",
            "fr": "Le 28 décembre 2026, le service d’assistance a indiqué qu’aucune initiative correspondant à notre demande d’accès gratuit à la recherche n’était actuellement disponible. Aucun crédit n’a été attribué à la suite de cette demande.",
            "zh": "2026年12月28日，支持团队说明目前没有与我们的免费研究访问请求相符的支持计划。本次咨询未获得额度。"
          },
          "Verda": {
            "en": "On 28 December 2026, support stated that no free-credit programme was currently offered. No credits were allocated through this enquiry.",
            "tr": "28 Aralık 2026 tarihinde destek ekibi, şu anda ücretsiz kredi programı sunulmadığını bildirdi. Bu başvuru üzerinden kredi tahsis edilmedi.",
            "ko": "2026년 12월 28일 지원팀은 현재 무료 크레딧 프로그램을 제공하지 않는다고 안내했습니다. 이 문의를 통해 크레딧은 배정되지 않았습니다.",
            "fr": "Le 28 décembre 2026, le service d’assistance a indiqué qu’aucun programme de crédits gratuits n’était actuellement proposé. Aucun crédit n’a été attribué à la suite de cette demande.",
            "zh": "2026年12月28日，支持团队说明目前不提供免费额度计划。本次咨询未获得额度。"
          }
        }
        self.assertEqual(reasons,expected)
        for lang in LANGS:
            guest=self.ns["project_pages_html"](lang,None,"content")
            for provider in expected:
                self.assertEqual(guest.count("<h3>"+escape(provider,quote=True)+"</h3>"),1)
                self.assertEqual(guest.count(escape(expected[provider][lang],quote=True)),1)
            self.assertEqual(guest.count('class="bvl-support-provider"'),81)

    def test_budget_categories_reconcile_exactly(self):
        from html import escape
        rows=self.ns["PUBLIC_BUDGET_BREAKDOWN_CENTS"]
        self.assertEqual(len(rows),9)
        p1,p2,p2expanded=map(sum,zip(*rows))
        self.assertEqual((p1,p2,p2expanded),(4960278,4564922,6688816))
        self.assertEqual(p1+p2+46145+428655,10000000)
        self.assertEqual(p1+p2expanded+46145+584762,12280001)
        for lang in LANGS:
            banner=self.ns["public_budget_html"](lang)
            detail=self.ns["public_budget_html"](lang,"about")
            self.assertIn('id="bvl-budget-open"',banner)
            self.assertIn('aria-controls="bvl-budget-breakdown"',banner)
            self.assertIn('<details id="bvl-budget-breakdown">',detail)
            self.assertEqual(detail.count('class="bvl-budget-table"'),2)
            self.assertEqual(detail.count('scope="row"'),15)
            self.assertIn(escape(self.ns["PUBLIC_BUDGET_BREAKDOWN_COPY"][lang][9],quote=True),detail)
            self.assertNotIn('data-member-archive',detail)

    def test_separate_globe_pause_control(self):
        for lang in LANGS:
            globe=self.ns["public_globe_motion_html"](lang)
            self.assertIn('id="bvl-globe-pause"',globe)
            self.assertIn('aria-pressed="false"',globe)
            self.assertNotIn('bvl-map-pause',globe)
        source=(ROOT/"app.py").read_text(encoding="utf8")
        self.assertIn("html[data-bvl-globe-paused=",source)
        self.assertIn("html[data-bvl-map-paused=",source)
        self.assertIn("budgetDisclosureIntent",source)

    def test_author_motivation_is_attributed_and_precedes_infographic(self):
        for lang in LANGS:
            c=self.ns["AUTHOR_MOTIVATION_COPY"][lang]
            fragment=self.ns["public_author_motivation_html"](lang)
            self.assertIn('id="bvl-author-motivation-title"',fragment)
            self.assertIn("Çağdaş İNAL",fragment)
            self.assertEqual(fragment.count("https://www.cagdasinal.com.tr/"),1)
            self.assertEqual(fragment.count("<p>"),3)
            full=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(full.count('id="bvl-author-motivation"'),1)
            self.assertLess(full.index('id="bvl-author-motivation"'),full.index('id="bvl-infographic"'))
            self.assertGreater(len(c[2]),60)
        self.assertIn("I want to understand how dependent people are becoming",self.ns["AUTHOR_MOTIVATION_COPY"]["en"][2])
        self.assertEqual(self.ns["AUTHOR_MOTIVATION_COPY"]["tr"][2:5],('Günümüzde insanların yapay zekâya ne kadar bağımlı hâle geleceğini ve bu bağımlılığın ne kadar doğru olduğunu anlamak istiyorum. Yapay zekâ veriyi bizden daha hızlı işleyebiliyor. Peki doğru işleyebiliyor mu? Bugün yanlış görünen bir kararın beş hamle ya da beş ay sonra doğru bir sonuca ulaşabileceğini öngörebiliyor mu?', 'Bir satranç oyunu gibi düşünelim. O an yanlış görünen bir hamle, sonraki on hamleyi düşündüğümüzde doğru bir karar olabilir. Ekonomide, piyasa koşullarında veya hava koşullarına bağlı kararlarımızda da benzer bir durum söz konusu. Yapay zekâ mevcut veriler üzerinden bir kararı yanlış değerlendirebilirken, insan geçmiş deneyimlerinden ve değişen koşullardan hareketle farklı bir sonuca ulaşabilir. Elbette insan da yanılabilir.', 'Benim araştırmak istediğim nokta tam olarak burada başlıyor: İnsan faktörünü tamamen devreden çıkarıp kontrolü yapay zekâya bırakmak ne kadar doğru ve etik? İnsan, yapay zekânın kararına nerede dur demeli? Yapay zekâ da insanın hatalı kararını hangi koşullarda sorgulamalı?'))
        self.assertIn("And under what circumstances should AI question a human decision?",self.ns["AUTHOR_MOTIVATION_COPY"]["en"][4])

    def test_public_quality_evidence_is_collapsed_and_scoped(self):
        for lang in LANGS:
            fragment=self.ns["public_quality_html"](lang)
            self.assertIn('<details id="bvl-quality-evidence"><summary>',fragment)
            self.assertNotIn(" open",fragment.split("<summary>",1)[0])
            self.assertIn("Atheris 3.1.0",fragment)
            self.assertIn("61",fragment)
            self.assertIn("99",fragment)
            self.assertRegex(fragment,r"3[., ]291[., ]929")
            self.assertEqual(fragment.count('target="_blank" rel="noopener noreferrer"'),6)
            self.assertNotIn("Scorecard",fragment)
            self.assertIn("8266cf49896dd2b0cec7bfb9f78829a3426009272e67bb24d49b902e4dfaafef",fragment)
            self.assertIn("611d577438ff5ee9b6b8011fc0c949e4b3016c8a3498beb42735788f99d9df80",fragment)
            self.assertIn("6ac51fab19d9da2602042c268a6144d04787ad7f",fragment)
            full=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(full.count('id="bvl-quality-evidence"'),1)
            self.assertLess(full.index('id="bvl-infographic"'),full.index('id="bvl-quality-evidence"'))
            self.assertLess(full.index('id="bvl-quality-evidence"'),full.index('id="bvl-budget-breakdown"'))
            for url in self.ns["PUBLIC_QUALITY_LINKS"]:
                self.assertEqual(fragment.count(url),1)

    def test_infographic_is_local_and_accessible(self):
        from html import escape
        import base64
        asset=ROOT/"bvl-research-infographic.webp"
        self.assertTrue(asset.is_file(),"Approved infographic asset must be present")
        raw=asset.read_bytes()
        self.assertEqual(raw[:4],b"RIFF")
        self.assertEqual(raw[8:12],b"WEBP")
        self.assertLess(len(raw),500000)
        supplement=(ROOT/"bvl-decision-scrutiny-infographic.webp").read_bytes()
        self.assertEqual(supplement[:4],b"RIFF")
        self.assertEqual(supplement[8:12],b"WEBP")
        self.assertLess(len(supplement),500000)
        self.assertEqual(__import__("hashlib").sha256(supplement).hexdigest(),"1fde2039f964ef34edf1334036dd5812c8deca6ca0b1c962379dee63b2432436")
        import hashlib
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"0b73e7769fe27acd5b1765e71911d2ef9fe7b882db0af920c97764f66a2c16c7")
        for lang in LANGS:
            rendered=self.ns["public_infographic_html"](lang)
            text=self.ns["PUBLIC_INFOGRAPHIC_COPY"][lang]
            self.assertIn('id="bvl-infographic-detail"',rendered)
            self.assertIn('id="bvl-infographic-secondary-detail"',rendered)
            self.assertIn('data:image/webp;base64,'+base64.b64encode(supplement).decode("ascii"),rendered)
            self.assertIn(escape(self.ns["PUBLIC_INFOGRAPHIC_SECONDARY_COPY"][lang][2],quote=True),rendered)
            self.assertIn('width="1530" height="2720"',rendered)
            self.assertIn('alt="'+escape(text[2],quote=True)+'"',rendered)
            self.assertIn(escape(text[3],quote=True),rendered)
            self.assertIn('data:image/webp;base64,'+base64.b64encode(raw).decode("ascii"),rendered)
            guest=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(guest.count('id="bvl-infographic"'),1)
            self.assertLess(guest.index('id="bvl-infographic"'),guest.index('id="bvl-about-budget"'))
            self.assertNotIn('data-member-archive=',guest)
