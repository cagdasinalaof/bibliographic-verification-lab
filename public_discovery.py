"""Read-only exact-path public discovery resources. No user data, paths or I/O per request."""
from pathlib import Path
from html.parser import HTMLParser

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
class _HeadComplete(Exception):
    """Stop parsing once the exact template head has ended."""


class _TemplateHead(HTMLParser):
    """Locate metadata spans in the trusted, pinned template, not sanitise HTML.

    Unsupported or malformed head markup is left unchanged. Only exact source
    spans are removed; scripts, styles, comments and the application body are
    never reconstructed or interpreted as metadata.
    """
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source=source
        self.lines=[0]+[i+1 for i,c in enumerate(source) if c=='\n']
        self.start=self.end=self.title=None
        self.opaque=None
        self.valid=True
        self.spans=[]

    def _offset(self):
        line,column=self.getpos()
        return self.lines[line-1]+column

    def handle_starttag(self,tag,attrs):
        offset=self._offset()
        raw=self.get_starttag_text()
        if self.start is None:
            if tag=='body':
                self.valid=False
                raise _HeadComplete
            if tag=='head' and raw=='<head>':
                self.start=offset+len(raw)
            return
        if self.opaque or self.title is not None:
            # Older HTMLParser versions do not implement title RCDATA.
            # Its content is not metadata. Refuse ambiguous nested markup.
            self.valid=False
            return
        if tag=='title':
            self.title=offset
        elif tag in ('script','style'):
            self.opaque=tag
        elif tag in ('meta','link'):
            values=dict(attrs)
            def normal(key):
                return (values.get(key) or '').lower()
            kind=normal('name') or normal('property')
            rel=normal('rel')
            if (tag=='meta' and (kind=='description' or kind.startswith(('og:','twitter:')))) or (
                    tag=='link' and rel in ('canonical','ard')):
                self.spans.append((offset,offset+len(raw)))
        elif tag!='base':
            # The pinned template has no nested/template/noscript elements.
            # Refuse to alter unfamiliar markup with different parsing rules.
            self.valid=False

    def handle_startendtag(self,tag,attrs):
        if tag in ('meta','link','base'):
            self.handle_starttag(tag,attrs)
        elif self.start is not None:
            self.valid=False

    def handle_endtag(self,tag):
        if self.start is None:
            return
        offset=self._offset()
        raw='</'+tag+'>'
        exact=self.source[offset:offset+len(raw)].lower()==raw
        if self.opaque:
            if tag==self.opaque and exact:
                self.opaque=None
            else:
                self.valid=False
            return
        if self.title is not None:
            if tag=='title' and exact:
                self.spans.append((self.title,offset+len(raw)))
                self.title=None
            else:
                self.valid=False
            return
        if tag=='head' and exact:
            self.end=offset
            raise _HeadComplete
        self.valid=False


def _raw_head(data):
    if len(data)>8*1024*1024: return data
    try:
        source=data.decode('utf-8')
        parser=_TemplateHead(source)
        try:
            parser.feed(source)
            parser.close()
        except _HeadComplete:
            pass
        if not parser.valid or parser.start is None or parser.end is None:
            return data
        if parser.title is not None or parser.opaque is not None:
            return data
        # Source slices retain all original bytes except the selected metadata
        # tags. A malformed or ambiguous template is returned unchanged.
        chunks=[source[:parser.start],'\n']
        cursor=parser.start
        for start,end in parser.spans:
            if not cursor<=start<=end<=parser.end:
                return data
            chunks.append(source[cursor:start])
            cursor=end
        chunks.extend((source[cursor:parser.end],_RAW_META.decode('ascii'),source[parser.end:]))
        return ''.join(chunks).encode('utf-8')
    except (UnicodeError,ValueError,AssertionError):
        return data

# A narrow policy protects the document without restricting Gradio's dynamic
# scripts, styles, workers or API connections. HF's official embed must remain
# usable; X-Frame-Options SAMEORIGIN would break that cross-origin frame.
_ROOT_SECURITY_HEADERS=(
    (b'x-content-type-options',b'nosniff'),
    (b'referrer-policy',b'strict-origin-when-cross-origin'),
    (b'permissions-policy',b'camera=(), microphone=(), geolocation=(), payment=(), usb=()'),
    (b'content-security-policy',b"base-uri 'self'; object-src 'none'; form-action 'self'; frame-ancestors 'self' https://huggingface.co"),
)


def _with_root_security_headers(message):
    """Add only missing headers; honour a pre-existing upstream policy."""
    headers=list(message.get('headers',[]))
    present={key.lower() for key,value in headers}
    headers.extend((key,value) for key,value in _ROOT_SECURITY_HEADERS if key not in present)
    return {**message,'headers':headers}


class PublicDiscoveryMiddleware:
    def __init__(self,app):
        self.app=app
        self.resources={path:(_BASE.joinpath(name).read_bytes(),kind.encode('ascii')) for path,(name,kind) in _RESOURCES.items()}

    async def __call__(self,scope,receive,send):
        if scope['type']=='http' and scope.get('method') in ('GET','HEAD') and scope.get('path')=='/':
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
                if b'text/html' in headers.get(b'content-type',b'').lower():
                    message=_with_root_security_headers(message)
                    if (scope.get('method')=='GET' and message['status']==200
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
