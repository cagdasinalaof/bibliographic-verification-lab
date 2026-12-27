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
            expected={"0":5,"1":2,"2":1,"3":1,"4":3,"9":63,"11":1,"5":1,"8":1,"10":1,"6":1,"7":1}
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
        self.assertEqual(digest,"c2f0f7d83304785944eeaea5dd9e05f7e386b7e1680cd75c0d32317d2563ccbe")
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
        self.assertEqual(source.count('gr.HTML(banner+public_budget_html(lang),elem_classes=["bvl-shell"])'),1)

    def test_minicpm_invitation_is_specific_not_an_award(self):
        from html import escape
        import ast
        tree=ast.parse((ROOT/"app.py").read_text(encoding="utf8"))
        reasons=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="support_provider_reasons")
        self.assertEqual(set(reasons),{"ModelBest / OpenBMB"})
        for lang in LANGS:
            guest=self.ns["project_pages_html"](lang,None,"content")
            self.assertEqual(guest.count("ModelBest / OpenBMB"),1)
            self.assertEqual(guest.count(escape(reasons["ModelBest / OpenBMB"][lang],quote=True)),1)
            self.assertEqual(guest.count('class="bvl-support-provider"'),81)
        self.assertEqual(reasons["ModelBest / OpenBMB"]["tr"],"MiniCPM Spark Academic Track programına e-postayla davet aldık. Başvurumuzu 27 Aralık 2026’da gönderdik. Başvurumuz alındı; ön değerlendirme sonucu 15 iş günü içinde bildirilecek.")
        self.assertEqual(reasons["ModelBest / OpenBMB"]['en'],'We received an email invitation to the MiniCPM Spark Academic Track programme. We submitted our application on 27 December 2026. Our application has been received; the preliminary review result will be communicated within 15 business days.')
        self.assertEqual(reasons["ModelBest / OpenBMB"]['ko'],'MiniCPM Spark Academic Track 프로그램의 이메일 초대를 받았습니다. 2026년 12월 27일에 신청서를 제출했습니다. 신청이 접수되었으며, 예비 심사 결과는 영업일 기준 15일 이내에 안내됩니다.')
        self.assertEqual(reasons["ModelBest / OpenBMB"]['fr'],'Nous avons reçu une invitation par e-mail au programme MiniCPM Spark Academic Track. Nous avons envoyé notre candidature le 27 décembre 2026. Notre candidature a bien été reçue ; le résultat de l’examen préliminaire nous sera communiqué sous 15 jours ouvrés.')
        self.assertEqual(reasons["ModelBest / OpenBMB"]['zh'],'我们通过电子邮件收到了 MiniCPM Spark Academic Track 计划的邀请。我们于2026年12月27日提交了申请。申请已被接收，初步审核结果将在15个工作日内通知我们。')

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
