"""Original conceptual wireframe: no external assets, scripts, telemetry or real data."""
from html import escape
from math import sin, cos, pi, sqrt

COPY={
'en':('EVIDENCE CONSTELLATION','Independent reference. Multiple perspectives.','A conceptual map of how fictional records, model assessments and an independent reference connect.','Records','Models','Independent reference','Review path','Conceptual illustration · not live data'),
'tr':('KANIT TAKIMYILDIZI','Bağımsız referans. Birden çok bakış.','Kurgusal kayıtların, model değerlendirmelerinin ve bağımsız referansın nasıl bağlandığını gösteren kavramsal harita.','Kayıtlar','Modeller','Bağımsız referans','İnceleme yolu','Kavramsal çizim · canlı veri değildir'),
'ko':('증거 연결망','독립 기준. 여러 관점.','가상 기록, 모델 평가 및 독립 기준이 연결되는 방식을 보여 주는 개념도입니다.','기록','모델','독립 기준','검토 경로','개념도 · 실시간 데이터 아님'),
'fr':('CONSTELLATION DE PREUVES','Référence indépendante. Perspectives multiples.','Carte conceptuelle des liens entre notices fictives, évaluations de modèles et référence indépendante.','Notices','Modèles','Référence indépendante','Parcours de vérification','Illustration conceptuelle · pas de données en direct'),
'zh':('证据星群','独立参考，多重视角。','展示虚构记录、模型评估与独立参考如何连接的概念图。','记录','模型','独立参考','复核路径','概念示意 · 非实时数据')
}

def evidence_svg(lang):
    eyebrow,headline,desc,records,models,reference,review,note=map(escape,COPY.get(lang,COPY['en']))
    # Orthographic sphere projected from an original analytic latitude/longitude mesh.
    cx,cy,r=430,260,198
    tilt=.32
    def projected(phi,theta):
        x=cos(phi)*sin(theta); y=sin(phi); z=cos(phi)*cos(theta)
        return cx+r*x,cy-r*(y*cos(tilt)-z*sin(tilt)),z*cos(tilt)+y*sin(tilt)
    def path_for(points):
        # Segment into visible and rear arcs. The rear mesh is intentionally faint.
        segments=[]
        for threshold,klass in [(True,'bvn-mesh-front'),(False,'bvn-mesh-back')]:
            current=[]
            for x,y,z in points:
                if (z>=0)==threshold:
                    current.append((x,y))
                elif current:
                    if len(current)>1: segments.append((klass,current))
                    current=[]
            if len(current)>1:segments.append((klass,current))
        return ''.join(f'<path class="{klass}" d="M '+' L '.join(f'{x:.1f} {y:.1f}' for x,y in points)+'"/>' for klass,points in segments)
    mesh=[]
    for deg in range(-60,61,20):
        mesh.append(path_for([projected(deg*pi/180,k*pi/180) for k in range(0,361,5)]))
    for deg in range(0,360,30):
        mesh.append(path_for([projected(k*pi/180,deg*pi/180) for k in range(-90,91,5)]))
    # Document/server-like satellites, constructed as original outline glyphs, no geographic claims.
    record_points=[(162,94,-18),(103,285,12),(258,425,-12),(643,99,15),(704,333,-14),(554,470,23)]
    record_svg=[]
    for x,y,a in record_points:
        record_svg.append(f'<g transform="translate({x} {y}) rotate({a})" class="bvn-record"><rect x="-14" y="-19" width="27" height="35" rx="2"/><path d="M -8 -11 H 7 M -8 -4 H 7 M -8 3 H 2 M 5 -19 L 13 -11 M 5 -19 V -11 H 13"/><circle cx="-16" cy="18" r="2"/></g>')
    model_points=[(215,185,-18),(614,207,16),(358,410,-5)]
    model_svg=[]
    for idx,(x,y,a) in enumerate(model_points,1):
        model_svg.append(f'<g transform="translate({x} {y}) rotate({a})" class="bvn-model"><rect x="-19" y="-12" width="38" height="24" rx="3"/><rect x="-40" y="-8" width="18" height="16"/><rect x="22" y="-8" width="18" height="16"/><path d="M -34 -8 V 8 M -28 -8 V 8 M 28 -8 V 8 M 34 -8 V 8 M -40 0 H -22 M 22 0 H 40 M -22 0 H -19 M 19 0 H 22"/><circle cx="0" cy="0" r="7"/><text transform="rotate({-a})" x="0" y="3" text-anchor="middle">M{idx}</text></g>')
    signal_paths=['M162 94 Q100 164 215 185 Q344 185 430 260','M103 285 Q174 360 258 425 Q305 422 358 410 Q399 351 430 260','M643 99 Q718 153 614 207 Q533 212 430 260','M704 333 Q633 392 614 207','M554 470 Q451 490 358 410']
    signals=''.join(f'<path class="bvn-path" d="{p}"/><path class="bvn-signal" style="--delay:{idx*.9:.1f}s" d="{p}"/>' for idx,p in enumerate(signal_paths))
    orbit=''.join(f'<ellipse cx="430" cy="260" rx="{rx}" ry="{ry}" transform="rotate({ang} 430 260)" class="bvn-orbit"/>' for rx,ry,ang in [(313,156,-30),(301,157,34),(330,196,-6)])
    return f'''<svg class="bvn-svg" viewBox="55 35 700 465" role="img" aria-label="{eyebrow}. {desc}" xmlns="http://www.w3.org/2000/svg">
    <defs><radialGradient id="bvn-glow"><stop stop-color="#233553" stop-opacity=".66"/><stop offset="1" stop-color="#101925" stop-opacity="0"/></radialGradient></defs>
    <ellipse cx="430" cy="260" rx="285" ry="220" fill="url(#bvn-glow)"/>
    <g class="bvn-orbit-turn">{orbit}</g><circle cx="430" cy="260" r="198" class="bvn-sphere"/>
    <g fill="none" class="bvn-world-turn">{''.join(mesh)}</g>
    <g>{signals}</g><g>{''.join(record_svg)}</g><g>{''.join(model_svg)}</g>
    <g transform="translate(430 260)" class="bvn-reference"><circle r="41" class="bvn-reference-ring"/><circle r="31"/><path d="M -24 0 H 24 M 0 -24 V 24 M -18 -18 L 18 18 M -18 18 L 18 -18"/><circle r="11" fill="#f08aa0"/><circle r="4" fill="#fff1f4"/></g>
    <g class="bvn-junctions"><circle cx="215" cy="185" r="3"/><circle cx="614" cy="207" r="3"/><circle cx="358" cy="410" r="3"/><circle cx="162" cy="94" r="3"/><circle cx="103" cy="285" r="3"/></g>
    </svg>'''

def evidence_network_html(lang,title=None,intro=None):
    eyebrow,headline,desc,records,models,reference,review,note=map(escape,COPY.get(lang,COPY['en']))
    main_title=escape(title) if title else headline
    main_intro=escape(intro) if intro else desc
    return f'''<section class="bvn-feature" aria-label="{eyebrow}">
      <div class="bvn-copy"><span class="bvn-eyebrow">{eyebrow}</span><h1>{main_title}</h1><span class="bvn-author">Çağdaş İNAL</span><p>{main_intro}</p>
      <ul class="bvn-legend"><li><span class="bvn-key bvn-key-record" aria-hidden="true"></span>{records}</li><li><span class="bvn-key bvn-key-model" aria-hidden="true"></span>{models}</li><li><span class="bvn-key bvn-key-reference" aria-hidden="true"></span>{reference}</li><li><span class="bvn-key bvn-key-review" aria-hidden="true"></span>{review}</li></ul>
      <p class="bvn-disclaimer">{note}</p></div>
      <div class="bvn-visual">{evidence_svg(lang)}</div></section>'''
