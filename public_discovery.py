"""Read-only exact-path public discovery resources. No user data, paths or I/O per request."""
from pathlib import Path

_BASE=Path(__file__).resolve().parent
# Fixed filenames, intentionally not derived from HTTP paths.
_RESOURCES={
    '/sitemap.xml':('sitemap.xml','application/xml; charset=utf-8'),
    '/llms.txt':('llms.txt','text/plain; charset=utf-8'),
    '/llm.txt':('llms.txt','text/plain; charset=utf-8'),
    '/llms-full.txt':('llms-full.txt','text/plain; charset=utf-8'),
    '/rss.xml':('rss.xml','application/rss+xml; charset=utf-8'),
    '/feed.xml':('rss.xml','application/rss+xml; charset=utf-8'),
}
# The pinned Gradio production SSR Node proxy forwards /gradio_api to Python.
_RESOURCES.update({'/gradio_api/bvl-discovery'+path:value for path,value in tuple(_RESOURCES.items())})
_RESOURCES['/gradio_api/bvl-discovery/overview.html']=('overview.html','text/html; charset=utf-8')
class PublicDiscoveryMiddleware:
    def __init__(self,app):
        self.app=app
        self.resources={path:(_BASE.joinpath(name).read_bytes(),kind.encode('ascii')) for path,(name,kind) in _RESOURCES.items()}

    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope.get('method') not in ('GET','HEAD') or scope.get('path') not in self.resources:
            return await self.app(scope,receive,send)
        data,kind=self.resources[scope['path']]
        headers=[
            (b'content-type',kind),(b'content-length',str(len(data)).encode('ascii')),
            (b'cache-control',b'public, max-age=300'),(b'x-content-type-options',b'nosniff')]
        if scope['path']=='/gradio_api/bvl-discovery/overview.html':
            headers.append((b'content-security-policy',b"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'") )
        await send({'type':'http.response.start','status':200,'headers':headers})
        await send({'type':'http.response.body','body':data if scope['method']=='GET' else b''})

def discovery_app_kwargs():
    from starlette.middleware import Middleware
    return {'middleware':[Middleware(PublicDiscoveryMiddleware)]}

def discovery_head():
    """Supported hydrated head; managed SSR raw HTML can retain platform defaults."""
    return '<link rel="alternate" type="application/rss+xml" title="Bibliographic Verification Lab updates" href="https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/rss.xml"><link rel="alternate" type="text/html" title="Public research overview" href="https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html"><script type="application/ld+json" id="bvl-discovery-schema">{"@type":"SoftwareApplication","name":"Bibliographic Verification Lab","url":"https://cagdasinal-bibliographic-verification-demo.hf.space/","applicationCategory":"ScienceApplication","description":"Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.","author":{"@type":"Person","name":"Çağdaş İNAL","sameAs":"https://orcid.org/0009-0006-2721-8749"},"isBasedOn":{"@type":"SoftwareSourceCode","codeRepository":"https://github.com/cagdasinalaof/bibliographic-verification-lab","name":"Bibliographic Verification Lab public source"},"@context":"https://schema.org"}</script><script id="bvl-discovery-metadata">'+_BASE.joinpath("public_metadata.js").read_text(encoding="utf-8")+"</script>"
