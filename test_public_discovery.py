"""Offline route tests, no provider calls. Run with Gradio 6.34.0 for integration test."""
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
import asyncio
try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except ImportError:
    FastAPI=TestClient=None
from public_discovery import PublicDiscoveryMiddleware, discovery_app_kwargs, discovery_head

ROOT=Path(__file__).resolve().parent
ROUTES={'/sitemap.xml':('sitemap.xml','application/xml'),'/llms.txt':('llms.txt','text/plain'),'/llm.txt':('llms.txt','text/plain'),'/llms-full.txt':('llms-full.txt','text/plain'),'/rss.xml':('rss.xml','application/rss+xml'),'/feed.xml':('rss.xml','application/rss+xml')}
ROUTES.update({"/gradio_api/bvl-discovery"+path:value for path,value in tuple(ROUTES.items())})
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
        for path,method,kind in (("/private","GET","http"),("/gradio_api/bvl-discovery/private.json","GET","http"),("/rss.xml","POST","http"),("/rss.xml","GET","websocket")):
            self.assertEqual(asyncio.run(request(path,method,kind))[0]["type"],"delegated")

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
        self.assertEqual(locations,['https://cagdasinal-bibliographic-verification-demo.hf.space/'])
        rss=ET.parse(ROOT/'rss.xml').getroot()
        items=rss.findall('channel/item')
        self.assertEqual(len(items),7)
        self.assertEqual(len({e.findtext('guid') for e in items}),len(items))
        for item in items:self.assertEqual(item.findtext('guid'),item.findtext('link'))
        self.assertIn('/rss.xml',discovery_head())
    @unittest.skipIf(FastAPI is None,"FastAPI optional fixture not installed")
    def test_gradio_exact_integration(self):
        try: import gradio as gr
        except ImportError:self.skipTest('Gradio fixture not installed')
        from gradio.routes import App
        with gr.Blocks() as demo: gr.Markdown('offline fixture')
        demo.queue(max_size=8)
        app=App.create_app(demo,app_kwargs=discovery_app_kwargs())
        client=TestClient(app)
        self.verify_routes(client)
        self.assertEqual(client.get('/config').status_code,200)
        self.assertNotEqual(client.get('/app.py').status_code,200)
        self.assertNotEqual(client.post('/rss.xml').status_code,200)
if __name__=='__main__':unittest.main(verbosity=2)
