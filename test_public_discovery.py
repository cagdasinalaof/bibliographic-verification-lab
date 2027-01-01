"""Offline route tests, no provider calls. Run with Gradio 6.34.0 for integration test."""
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
import asyncio
import base64
import json
from html.parser import HTMLParser
try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except ImportError:
    FastAPI=TestClient=None
from public_discovery import PublicDiscoveryMiddleware, discovery_app_kwargs, discovery_head, _raw_head

ROOT=Path(__file__).resolve().parent
ROUTES={'/sitemap.xml':('sitemap.xml','application/xml'),'/llms.txt':('llms.txt','text/plain'),'/llm.txt':('llms.txt','text/plain'),'/llms-full.txt':('llms-full.txt','text/plain'),'/rss.xml':('rss.xml','application/rss+xml'),'/feed.xml':('rss.xml','application/rss+xml')}
ROUTES.update({"/gradio_api/bvl-discovery"+path:value for path,value in tuple(ROUTES.items())})
ROUTES["/gradio_api/bvl-discovery/overview.html"]=("overview.html","text/html")
ROUTES.update({
    "/overview.html": ("overview.html", "text/html"),
    "/robots.txt": ("robots.txt", "text/plain"),
    "/.well-known/ard.json": ("ard.json", "application/json"),
    "/.well-known/ai-catalog.json": ("ard.json", "application/json"),
    "/skills/bibliographic-verification/SKILL.md": ("public-agent-skill.md", "text/markdown"),
    "/google67f2ede182915497.html": ("google67f2ede182915497.html", "text/html"),
})
class PublicDiscoveryTests(unittest.TestCase):
    def test_asgi_exact_paths_without_dependencies(self):
        async def fake(scope,receive,send):
            await send({"type":"delegated","scope":scope})
        app=PublicDiscoveryMiddleware(fake)
        async def request(path,method="GET",kind="http"):
            results=[]
            async def send(x): results.append(x)
            async def receive(): return {}
            await app({"type":kind,"path":path,"method":method},receive,send)
            return results
        for path,(filename,kind) in ROUTES.items():
            with self.subTest(path=path):
                messages=asyncio.run(request(path)); head=asyncio.run(request(path,"HEAD"))
                self.assertEqual(messages[0]["status"],200)
                self.assertEqual(dict(messages[0]["headers"])[b"content-type"],(kind+"; charset=utf-8").encode())
                self.assertEqual(messages[1]["body"],(ROOT/filename).read_bytes())
                self.assertEqual(head[1]["body"],b"")
                headers=dict(messages[0]["headers"])
                if filename=="overview.html": self.assertIn(b"default-src",headers[b"content-security-policy"])
                else: self.assertNotIn(b"content-security-policy",headers)
        for path,method,kind in (("/private","GET","http"),("/overview.html/more","GET","http"),("/gradio_api/bvl-discovery/overview.html/more","GET","http"),("/gradio_api/bvl-discovery/overview.html","POST","http"),("/gradio_api/bvl-discovery/private.json","GET","http"),("/rss.xml","POST","http"),("/rss.xml","GET","websocket")):
            self.assertEqual(asyncio.run(request(path,method,kind))[0]["type"],"delegated")

    def test_root_headers_scope_and_existing_policy(self):
        async def request(path="/", method="GET", content_type=b"text/html; charset=utf-8",
                          extra=(), status=200, streaming=False):
            original=b"<html><head></head><body>fixture</body></html>"
            messages=[]
            async def fake(scope,receive,send):
                await send({"type":"http.response.start","status":status,
                            "headers":[(b"content-type",content_type),
                                       (b"content-length",str(len(original)).encode())]+list(extra)})
                if method=="HEAD":
                    await send({"type":"http.response.body","body":b""})
                elif streaming:
                    await send({"type":"http.response.body","body":original[:20],"more_body":True})
                    await send({"type":"http.response.body","body":original[20:]})
                else:
                    await send({"type":"http.response.body","body":original})
            async def send(message):messages.append(message)
            async def receive():return {}
            app=PublicDiscoveryMiddleware(fake)
            await app({"type":"http","path":path,"method":method},receive,send)
            return messages,original

        def verify(messages):
            headers=dict(messages[0]["headers"])
            self.assertEqual(headers[b"x-content-type-options"],b"nosniff")
            self.assertEqual(headers[b"referrer-policy"],b"strict-origin-when-cross-origin")
            self.assertIn(b"camera=()",headers[b"permissions-policy"])
            policy=headers[b"content-security-policy"]
            self.assertIn(b"frame-ancestors 'self' https://huggingface.co",policy)
            self.assertIn(b"object-src 'none'",policy)
            self.assertIn(b"base-uri 'self'",policy)
            self.assertNotIn(b"script-src",policy)
            self.assertNotIn(b"default-src",policy)
            self.assertNotIn(b"x-frame-options",headers)

        normal,_=asyncio.run(request())
        verify(normal)
        self.assertIn(b"Bibliographic Verification Lab",normal[1]["body"])
        self.assertEqual(int(dict(normal[0]["headers"])[b"content-length"]),len(normal[1]["body"]))
        for kwargs in ({"method":"HEAD"},{"status":404},{"streaming":True},
                       {"extra":((b"content-encoding",b"gzip"),)}):
            messages,original=asyncio.run(request(**kwargs));verify(messages)
            self.assertEqual(b"".join(x["body"] for x in messages[1:]),b"" if kwargs.get("method")=="HEAD" else original)
        for kwargs in ({"path":"/gradio_api/config"},{"content_type":b"application/json"},{"method":"POST"}):
            messages,_=asyncio.run(request(**kwargs))
            self.assertNotIn(b"content-security-policy",dict(messages[0]["headers"]))
        prior=((b"Content-Security-Policy",b"frame-ancestors 'none'"),(b"Referrer-Policy",b"no-referrer"))
        messages,_=asyncio.run(request(extra=prior))
        headers=[(key.lower(),value) for key,value in messages[0]["headers"]]
        self.assertEqual([value for key,value in headers if key==b"content-security-policy"],[prior[0][1]])
        self.assertEqual([value for key,value in headers if key==b"referrer-policy"],[prior[1][1]])

    def setUp(self):
        if FastAPI is None: return
        self.app=FastAPI(**discovery_app_kwargs())
        @self.app.get('/')
        def existing():return {'unchanged':True}
        @self.app.post('/rss.xml')
        def existing_post():return {'existing_post':True}
        self.client=TestClient(self.app)

    def verify_routes(self,client):
        for path,(filename,kind) in ROUTES.items():
            with self.subTest(path=path):
                response=client.get(path)
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.content,(ROOT/filename).read_bytes())
                self.assertEqual(response.headers['content-type'],kind+'; charset=utf-8')
                self.assertEqual(response.headers['x-content-type-options'],'nosniff')
                self.assertFalse(response.cookies)
                head=client.head(path)
                self.assertEqual(head.status_code,200)
                self.assertFalse(head.content)
                self.assertEqual(head.headers['content-length'],str(len(response.content)))
    @unittest.skipIf(FastAPI is None,"FastAPI optional fixture not installed")
    def test_allowlisted_routes(self): self.verify_routes(self.client)
    @unittest.skipIf(FastAPI is None,"FastAPI optional fixture not installed")
    def test_delegation_and_no_broad_path(self):
        self.assertEqual(self.client.get('/').json(),{'unchanged':True})
        self.assertEqual(self.client.post('/rss.xml').json(),{'existing_post':True})
        for path in ('/app.py','/public_discovery.py','/files/sitemap.xml','/sitemap.xml/more','/private.json','/rss.xml/secret','/gradio_api/bvl-discovery/private.json','/gradio_api/bvl-discovery/app.py'):
            self.assertEqual(self.client.get(path).status_code,404)
    def test_public_xml(self):
        sitemap=ET.parse(ROOT/'sitemap.xml').getroot()
        locations=[e.text for e in sitemap.iter('{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
        self.assertEqual(locations,['https://cagdasinal-bibliographic-verification-demo.hf.space/','https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html'])
        rss=ET.parse(ROOT/'rss.xml').getroot()
        items=rss.findall('channel/item')
        self.assertEqual(len(items),15)
        self.assertEqual(items[0].findtext("pubDate"),"Sun, 27 Dec 2026 15:13:18 GMT")
        from email.utils import parsedate_to_datetime
        dated=[parsedate_to_datetime(i.findtext("pubDate")) for i in items if i.find("pubDate") is not None]
        self.assertEqual(len(dated),14)
        self.assertEqual(dated,sorted(dated,reverse=True))
        self.assertEqual(sum(i.find("pubDate") is None for i in items),1)
        self.assertIn("/collections/",items[-1].findtext("link"))
        self.assertEqual(len({e.findtext('guid') for e in items}),len(items))
        for item in items:self.assertEqual(item.findtext('guid'),item.findtext('link'))
        self.assertIn('/rss.xml',discovery_head())
    def test_verified_root_discovery_files(self):
        origin = 'https://cagdasinal-bibliographic-verification-demo.hf.space/'
        expected = base64.b64decode('Z29vZ2xlLXNpdGUtdmVyaWZpY2F0aW9uOiBnb29nbGU2N2YyZWRlMTgyOTE1NDk3Lmh0bWw=')
        self.assertEqual((ROOT/'google67f2ede182915497.html').read_bytes(), expected)
        self.assertEqual(len(expected),53)
        robots=(ROOT/'robots.txt').read_text()
        self.assertIn('Sitemap: '+origin+'sitemap.xml',robots)
        self.assertIn('Agentmap: '+origin+'.well-known/ard.json',robots)
        ard=json.loads((ROOT/'ard.json').read_bytes())
        self.assertEqual(ard['specVersion'],'0.91')
        self.assertEqual(len(ard['entries']),1)
        entry=ard['entries'][0]
        self.assertEqual(entry['type'],'application/agent-skills+md')
        self.assertEqual(entry['url'],origin+'skills/bibliographic-verification/SKILL.md')
        skill=(ROOT/'public-agent-skill.md').read_text()
        self.assertIn('name: bibliographic-verification',skill)
        self.assertIn('Do not execute or trigger any model',skill)

    def test_raw_root_head_preserves_body_and_scripts(self):
        sample=(b'<html><head><meta name="description" content="old">'
                b'<meta property="og:title" content="old"><meta property="og:title" content="duplicate">'
                b'<link rel="canonical" href="https://example.invalid/">'
                b'<script>const literal="<meta name=description content=unchanged>";</script>' 
                b'</head><body><meta name="description" content="body"></body></html>')
        out=_raw_head(sample)
        self.assertEqual(out.split(b'<body>')[1],sample.split(b'<body>')[1])
        self.assertIn(sample[sample.index(b'<script>'):sample.index(b'</script>')+9],out)
        self.assertNotIn(b'content="old"',out)
        self.assertEqual(_raw_head(b'not a Gradio template'),b'not a Gradio template')
        self.assertEqual(_raw_head(b'x'*(8*1024*1024+1)),b'x'*(8*1024*1024+1))

    def test_raw_head_malformed_script_end_is_unchanged(self):
        for closing in (b'</script\t\n bar>',b'</script/>',b'</style foo>'):
            tag=b'style' if b'style' in closing else b'script'
            source=(b'<html><head><meta name="description" content="old">'
                    b'<'+tag+b'>literal "<meta name=description content=untouched>"'
                    +closing+b'<meta name="description" content="after">'
                    b'</head><body>unmodified</body></html>')
            self.assertEqual(_raw_head(source),source,closing)
        for source in (b'<html><head><script>const a="</head>";',
                       b'<!-- <head> --> <body>unmodified</body>',
                       b'<html><head><template><meta name="description" content="nested"></template></head></html>',
                       b'<html><head>\xff</head></html>'):
            self.assertEqual(_raw_head(source),source)

    def test_raw_head_preserves_non_metadata_exactly(self):
        script=(b'<script id="data" type="application/json">{"literal":"</head> <meta name=description content=unchanged>"}</script>')
        other=b'<script src="/assets/app.js" defer></script>'
        style=b'<style>body::before {content:"<meta name=description content=untouched>"}</style>'
        comment=b'<!-- <meta name="description" content="not a tag"> -->'
        unicode=b'<link rel="alternate" title="caf\xc3\xa9" href="/sample">'
        body=b'<body>Exact body <script>const literal="</head>";</script></body></html>'
        source=(b'<!doctype html><html><head><meta name="description" content="old">'
                b'<title>Original title</title>'+script+other+style+comment+unicode
                +b'<link rel="canonical" href="https://example.invalid/">'
                b'<meta property="og:image:alt" content="old alt"></head>'+body)
        result=_raw_head(source)
        self.assertNotEqual(result,source)
        self.assertTrue(result.endswith(body))
        for item in (script,other,style,comment,unicode):
            self.assertIn(item,result)
        self.assertNotIn(b'content="old"',result)
        self.assertNotIn(b'old alt',result)
        self.assertNotIn(b'Original title',result)
        self.assertEqual(result.count(b'<title>Bibliographic Verification Lab</title>'),1)

    def test_public_overview_semantics(self):
        from html.parser import HTMLParser
        import json
        class Parse(HTMLParser):
            def __init__(self):
                super().__init__(); self.tags=[]; self.schemas=[]; self.ld=False
            def handle_starttag(self,tag,attrs):
                a=dict(attrs); self.tags.append((tag,a)); self.ld=tag=="script" and a.get("type")=="application/ld+json"
            def handle_data(self,text):
                if self.ld: self.schemas.append(json.loads(text))
            def handle_endtag(self,tag):
                if tag=="script": self.ld=False
        p=Parse();p.feed((ROOT/"overview.html").read_text(encoding="utf-8"))
        canon=[a["href"] for t,a in p.tags if t=="link" and a.get("rel")=="canonical"]
        self.assertEqual(canon,["https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html"])
        self.assertEqual(sum(t=="h1" for t,a in p.tags),1)
        self.assertEqual({a.get("lang") for t,a in p.tags if t=="section"},{"en","tr","ko","fr","zh-Hans"})
        self.assertEqual(len(p.schemas),1)
        self.assertEqual(p.schemas[0]["url"],canon[0])
        self.assertEqual(p.schemas[0]["about"]["url"],"https://cagdasinal-bibliographic-verification-demo.hf.space/")
        self.assertFalse(any(t in {"form","iframe","input"} or (t=="script" and a.get("type")!="application/ld+json") or any(k.startswith("on") for k in a) for t,a in p.tags))
        self.assertTrue(any(t=="meta" and a.get("name")=="description" for t,a in p.tags))
        self.assertIn("bvl-discovery-metadata",discovery_head())
        self.assertIn("bvl-discovery-schema",discovery_head())
    @unittest.skipIf(FastAPI is None,"FastAPI optional fixture not installed")
    def test_gradio_exact_integration(self):
        try: import gradio as gr
        except ImportError:self.skipTest('Gradio fixture not installed')
        from gradio.routes import App
        with gr.Blocks() as demo: gr.Markdown('offline fixture')
        demo.queue(max_size=8)
        # Direct App fixture bypasses launch(). Populate the pinned Gradio
        # theme config exactly as launch() does so raw HTML may render.
        demo.theme=gr.themes.Default()
        demo.config=demo.get_config_file()
        app=App.create_app(demo,app_kwargs=discovery_app_kwargs())
        client=TestClient(app)
        self.verify_routes(client)
        self.assertEqual(client.get('/config').status_code,200)
        self.assertEqual(client.get('/gradio_api/info').status_code,200)
        root = client.get('/')
        self.assertEqual(root.status_code,200)
        self.assertEqual(root.headers['x-content-type-options'],'nosniff')
        self.assertEqual(root.headers['referrer-policy'],'strict-origin-when-cross-origin')
        self.assertIn("frame-ancestors 'self' https://huggingface.co",root.headers['content-security-policy'])
        self.assertIn('camera=()',root.headers['permissions-policy'])
        self.assertNotIn('x-frame-options',root.headers)
        self.assertNotIn('content-security-policy',client.get('/config').headers)
        self.assertEqual(int(root.headers['content-length']),len(root.content))
        class Parse(HTMLParser):
            def __init__(self): super().__init__(); self.tags=[]
            def handle_starttag(self,t,a): self.tags.append((t,dict(a)))
        parser=Parse();parser.feed(root.text)
        for rel in ('canonical','ard'):
            self.assertEqual(len([a for t,a in parser.tags if t=='link' and a.get('rel')==rel]),1)
        for name in ('description','og:title','og:description','og:url','og:type','twitter:card','twitter:title','twitter:description'):
            self.assertEqual(len([a for t,a in parser.tags if t=='meta' and (a.get('name') or a.get('property'))==name]),1,name)
        self.assertIn('<title>Bibliographic Verification Lab</title>',root.text)
        self.assertIn('window.gradio_config =',root.text)
        self.assertIn('window.gradio_api_info =',root.text)
        for path in ('/.well-known/ard.json','/skills/bibliographic-verification/SKILL.md','/google67f2ede182915497.html'):
            self.assertNotEqual(client.post(path).status_code,200,path)
        self.assertNotEqual(client.get('/app.py').status_code,200)
        self.assertNotEqual(client.post('/rss.xml').status_code,200)
if __name__=='__main__':unittest.main(verbosity=2)
