"""Read-only exact-path public discovery resources. No user data, paths or I/O per request."""
from pathlib import Path
import re

_BASE=Path(__file__).resolve().parent
# Fixed filenames, intentionally not derived from HTTP paths.
_RESOURCES={
    '/sitemap.xml':('sitemap.xml','application/xml; charset=utf-8'),
    '/llms.txt':('llms.txt','text/plain; charset=utf-8'),
    '/llm.txt':('llms.txt','text/plain; charset=utf-8'),
    '/llms-full.txt':('llms-full.txt','text/plain; charset=utf-8'),
    '/rss.xml':('rss.xml','application/rss+xml; charset=utf-8'),
    '/feed.xml':('rss.xml','application/rss+xml; charset=utf-8'),
    '/overview.html':('overview.html','text/html; charset=utf-8'),
}
# The pinned Gradio production SSR Node proxy forwards /gradio_api to Python.
_RESOURCES.update({'/gradio_api/bvl-discovery'+path:value for path,value in tuple(_RESOURCES.items())})
_RESOURCES.update({
    '/robots.txt':('robots.txt','text/plain; charset=utf-8'),
    '/.well-known/ard.json':('ard.json','application/json; charset=utf-8'),
    '/.well-known/ai-catalog.json':('ard.json','application/json; charset=utf-8'),
    '/skills/bibliographic-verification/SKILL.md':('public-agent-skill.md','text/markdown; charset=utf-8'),
    '/google67f2ede182915497.html':('google67f2ede182915497.html','text/html; charset=utf-8'),
})

# Gradio's pinned CSR template renders generic and duplicate social tags; the
# `head=` parameter is delivered later on hydration. Only the static, exact
# root HTML response is adapted. The application body, API streams, cookies,
# queue, errors, authentication and model paths remain wholly untouched.
_TITLE=b'Bibliographic Verification Lab'
_DESCRIPTION=b'Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.'
_ORIGIN=b'https://cagdasinal-bibliographic-verification-demo.hf.space/'
_ARD=_ORIGIN+b'.well-known/ard.json'
_RAW_META=(b'<title>'+_TITLE+b'</title>\n'
    +b'<meta name="description" content="'+_DESCRIPTION+b'">\n'
    +b'<link rel="canonical" href="'+_ORIGIN+b'">\n'
    +b'<link rel="ard" type="application/json" href="'+_ARD+b'">\n'
    +b'<meta property="og:title" content="'+_TITLE+b'">\n'
    +b'<meta property="og:type" content="website">\n'
    +b'<meta property="og:url" content="'+_ORIGIN+b'">\n'
    +b'<meta property="og:description" content="'+_DESCRIPTION+b'">\n'
    +b'<meta name="twitter:card" content="summary">\n'
    +b'<meta name="twitter:title" content="'+_TITLE+b'">\n'
    +b'<meta name="twitter:description" content="'+_DESCRIPTION+b'">\n')
_META_REMOVE=re.compile(rb'<meta\b(?=[^>]*\b(?:name|property)\s*=\s*["\'](?:description|og:[a-z]+|twitter:[a-z]+)["\'])[^>]*>',re.I)
_LINK_REMOVE=re.compile(rb'<link\b(?=[^>]*\brel\s*=\s*["\'](?:canonical|ard)["\'])[^>]*>',re.I)
_TITLE_REMOVE=re.compile(rb'<title\b[^>]*>[^<]*</title\s*>',re.I)

def _raw_head(data):
    if len(data)>8*1024*1024: return data
    # Exact pinned HTML template delimiters. Do not rewrite unknown markup.
    start=data.find(b'<head>'); end=data.find(b'</head>',start+6)
    if start<0 or end<0:return data
    head=data[start+6:end]
    # Only modify actual tags outside script/style raw text. Preserve inline
    # Gradio config/scripts byte-for-byte, including private session routing.
    segments=re.split(rb'(<(?:script|style)\b[^>]*>.*?</(?:script|style)\s*>)',head,flags=re.I|re.S)
    for i in range(0,len(segments),2):
        segments[i]=_TITLE_REMOVE.sub(b'',_LINK_REMOVE.sub(b'',_META_REMOVE.sub(b'',segments[i])))
    return data[:start+6]+b'\n'+b''.join(segments)+_RAW_META+data[end:]

class PublicDiscoveryMiddleware:
    def __init__(self,app):
        self.app=app
        self.resources={path:(_BASE.joinpath(name).read_bytes(),kind.encode('ascii')) for path,(name,kind) in _RESOURCES.items()}

    async def __call__(self,scope,receive,send):
        if scope['type']=='http' and scope.get('method')=='GET' and scope.get('path')=='/':
            return await self._serve_root(scope,receive,send)
        if scope['type']!='http' or scope.get('method') not in ('GET','HEAD') or scope.get('path') not in self.resources:
            return await self.app(scope,receive,send)
        data,kind=self.resources[scope['path']]
        headers=[
            (b'content-type',kind),(b'content-length',str(len(data)).encode('ascii')),
            (b'cache-control',b'public, max-age=300'),(b'x-content-type-options',b'nosniff')]
        if scope['path'] in ('/overview.html','/gradio_api/bvl-discovery/overview.html'):
            headers.append((b'content-security-policy',b"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'") )
        await send({'type':'http.response.start','status':200,'headers':headers})
        await send({'type':'http.response.body','body':data if scope['method']=='GET' else b''})

    async def _serve_root(self,scope,receive,send):
        pending=None
        async def emit(message):
            nonlocal pending
            if message['type']=='http.response.start':
                headers=dict(message.get('headers',[]))
                if (message['status']==200 and b'text/html' in headers.get(b'content-type',b'')
                        and headers.get(b'content-encoding',b'identity')==b'identity'):
                    pending=message
                    return
            elif message['type']=='http.response.body' and pending is not None:
                # TemplateResponse has a single complete body. For streaming
                # or non-HTML responses, do not accumulate or transform bytes.
                first=pending;pending=None
                if not message.get('more_body',False):
                    data=message.get('body',b'');updated=_raw_head(data)
                    if updated!=data:
                        first={**first,'headers':[(k,v) for k,v in first['headers'] if k.lower() not in (b'content-length',b'etag')]+[(b'content-length',str(len(updated)).encode('ascii'))]}
                        message={**message,'body':updated}
                await send(first)
            await send(message)
        return await self.app(scope,receive,emit)

def discovery_app_kwargs():
    from starlette.middleware import Middleware
    return {'middleware':[Middleware(PublicDiscoveryMiddleware)]}

def discovery_head():
    """Supported hydrated head; managed SSR raw HTML can retain platform defaults."""
    return '<link rel="alternate" type="application/rss+xml" title="Bibliographic Verification Lab updates" href="https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/rss.xml"><link rel="alternate" type="text/html" title="Public research overview" href="https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html"><script type="application/ld+json" id="bvl-discovery-schema">{"@type":"SoftwareApplication","name":"Bibliographic Verification Lab","url":"https://cagdasinal-bibliographic-verification-demo.hf.space/","applicationCategory":"ScienceApplication","description":"Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.","author":{"@type":"Person","name":"Çağdaş İNAL","sameAs":"https://orcid.org/0009-0006-2721-8749"},"isBasedOn":{"@type":"SoftwareSourceCode","codeRepository":"https://github.com/cagdasinalaof/bibliographic-verification-lab","name":"Bibliographic Verification Lab public source"},"@context":"https://schema.org"}</script><script id="bvl-discovery-metadata">'+_BASE.joinpath("public_metadata.js").read_text(encoding="utf-8")+"</script>"
