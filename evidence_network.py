"""Original conceptual wireframe: no external assets, scripts, telemetry or real data."""
from html import escape
from globe_geometry import world_groups
from bvl_globe import globe_html
from math import sin,cos,sqrt,pi,atan2

COPY={
'en':('EVIDENCE CONSTELLATION','Independent reference. Multiple perspectives.','A conceptual map of how fictional records, model assessments and an independent reference connect.','Records','Models','Independent reference','Review path','Conceptual illustration · not live data'),
'tr':('KANIT TAKIMYILDIZI','Bağımsız referans. Birden çok bakış.','Kurgusal kayıtların, model değerlendirmelerinin ve bağımsız referansın nasıl bağlandığını gösteren kavramsal harita.','Kayıtlar','Modeller','Bağımsız referans','İnceleme yolu','Kavramsal çizim · canlı veri değildir'),
'ko':('증거 연결망','독립 기준. 여러 관점.','가상 기록, 모델 평가 및 독립 기준이 연결되는 방식을 보여 주는 개념도입니다.','기록','모델','독립 기준','검토 경로','개념도 · 실시간 데이터 아님'),
'fr':('CONSTELLATION DE PREUVES','Référence indépendante. Perspectives multiples.','Carte conceptuelle des liens entre notices fictives, évaluations de modèles et référence indépendante.','Notices','Modèles','Référence indépendante','Parcours de vérification','Illustration conceptuelle · pas de données en direct'),
'zh':('证据星群','独立参考，多重视角。','展示虚构记录、模型评估与独立参考如何连接的概念图。','记录','模型','独立参考','复核路径','概念示意 · 非实时数据')
}

def satellite_shape(variant):
    # Original engineering-inspired outlines: compact bus, ~3x bus total panel span,
    # cell divisions, mounting spars, antenna/dish details. Local longitudinal axis
    # aligns with the orbital tangent from the parent projection.
    solar = '<g fill="#142637" stroke="#96abc1" stroke-width=".95">'
    for left in (-47,15):
        solar += f'<rect x="{left}" y="-8" width="32" height="16" rx=".8"/>'
        solar += f'<path d="M{left} -2.7 H{left+32} M{left} 2.7 H{left+32}" opacity=".7"/>'
        solar += ''.join(f'<path d="M{left+k*32/6:.2f} -8 V8" opacity=".72"/>' for k in range(1,6))
    solar += '</g><path d="M-15 0H-10 M10 0H15" stroke="#b2bfce" stroke-width="1.7"/>'
    if variant==0: # cube bus, compact directional dish and sensor head
        bus='<path d="M-10 -10L5 -13 12 -7V10L-5 13 -10 7Z" fill="#203243"/><path d="M-10 -10L-5 -4 12 -7 M-5 -4V13 M5 -13L12 -7"/><path d="M-2 -2L7 -3V5L-2 6Z" fill="#101925"/><circle cx="2.5" cy="1.5" r="2.2"/><path d="M1 -13V-21 M-6 -26Q2 -18 8 -26 M-6 -26L1 -21 8 -26 M1 -21V-28"/><path d="M-5 13V18 M7 10V15"/>'
    elif variant==1: # long bus / cylindrical instrument barrel
        bus='<path d="M-10 -13H9L13 -8V8L9 13H-10L-13 8V-8Z" fill="#263746"/><ellipse cx="0" cy="-9" rx="10" ry="4"/><path d="M-10 -9V8 M10 -9V8 M-10 8Q0 14 10 8 M-7 -3H7 M-7 4H7"/><ellipse cx="0" cy="-12" rx="5" ry="2"/><path d="M-3 -13L-3 -22 3 -25 M5 13L7 19 M-5 13L-7 19"/>'
    else: # dual aperture bus with gimballed side dish
        bus='<path d="M-11 -9L-4 -14 11 -10 13 8 4 13 -11 9Z" fill="#203243"/><path d="M-11 -9L4 -5 11 -10 M4 -5V13"/><circle cx="-4" cy="2" r="5"/><circle cx="-4" cy="2" r="2"/><path d="M4 -14V-20 M4 -20L13 -22 M6 -27Q13 -29 18 -24 M6 -27L13 -22 18 -24 M-9 9L-13 16 M7 11L11 16"/>'
    return solar+'<g fill="none" stroke="#acbbcc" stroke-width="1.15" stroke-linejoin="round" stroke-linecap="round">'+bus+'</g>'

def evidence_svg(lang):
    eyebrow,headline,desc,records,models,reference,review,note=map(escape,COPY.get(lang,COPY['en']))
    mesh=world_groups()
    # Orbits share the same globe centre. The projected ellipse is an inclined circular orbit.
    # Satellite position, tangent, and front/back depth use the identical parametric trajectory.
    cx,cy,r=430,260,198
    orbits=[(248,112,-28),(276,171,35),(306,83,-5),(244,130,74)]
    phases=[[.30,2.7,4.15],[.85,2.15,5.55],[.52,3.1,4.75],[.7,2.85,5.4]]
    def orbital(orb,t):
        major,minor,angle=orb; a=angle*pi/180
        x=major*cos(t);y=minor*sin(t);z=sqrt(major**2-minor**2)*sin(t)
        return cx+x*cos(a)-y*sin(a),cy+x*sin(a)+y*cos(a),z
    orbit_paths=[]; satellites=[]; visible_nodes=[]
    for i,orb in enumerate(orbits):
        for front in (False,True):
            segments=[]; current=[]
            for k in range(145):
                t=2*pi*k/144
                x,y,z=orbital(orb,t);outside=(x-cx)**2+(y-cy)**2>=r*r
                if (z>=0)==front and (front or outside): current.append((x,y))
                elif current: segments.append(current);current=[]
            if current:segments.append(current)
            for seg in segments:
                if len(seg)>1:
                    d='M '+' L '.join(f'{x:.1f} {y:.1f}' for x,y in seg)
                    orbit_paths.append(f'<path d="{d}" fill="none" stroke="#667b95" stroke-width=".8" opacity="{.34 if front else .13}" />')
        for j,t in enumerate(phases[i]):
            x,y,z=orbital(orb,t)
            if z<0 and (x-cx)**2+(y-cy)**2<r*r:continue
            x2,y2,_=orbital(orb,t+.01);angle=atan2(y2-y,x2-x)*180/pi
            scale=.64+.24*max(0,z/300);opacity=.88 if z>=0 else .37
            satellites.append(f'<g transform="translate({x:.1f} {y:.1f}) rotate({angle:.1f}) scale({scale:.2f})" opacity="{opacity}" class="bvg-satellite">{satellite_shape((i+j)%3)}</g>')
            if z>=0:visible_nodes.append((x,y,z))
    # Explicit communication endpoints: same coordinates for path and visible dots.
    # Anchor positions are fixed conceptual earth/reference nodes, not real signals.
    visible_nodes.sort(key=lambda p:p[2],reverse=True)
    anchors=[(430,260)]*4
    signal_paths=[]; earth_points=[]; satellite_points=[]
    for (x,y,_),(ex,ey) in zip(visible_nodes[:4],anchors):
        sx,sy=f'{x:.1f}',f'{y:.1f}'
        mx=(x+ex)/2;my=(y+ey)/2-18
        # The start belongs to the same projected satellite bus; no overlay/dash gap.
        signal_paths.append(f'<path class="bvn-path" d="M{sx} {sy} Q{mx:.1f} {my:.1f} {ex} {ey}" fill="none" stroke="#d96a8b" stroke-width="1.4" stroke-linecap="round" style="opacity:.86"/>')
        earth_points.append(f'<circle class="bvg-earth-signal-node" cx="{ex}" cy="{ey}" r="3.6" fill="#e38aa4" stroke="#301b29" stroke-width=".8"/>')
        # Render above bus geometry, so the physical termination is visible.
        satellite_points.append(f'<circle class="bvg-sat-signal-node" cx="{sx}" cy="{sy}" r="2.8" fill="#f2b0c3" stroke="#571d34" stroke-width=".9"/>')
    signals=''.join(signal_paths)
    orbit=''.join(orbit_paths)
    orbit_nodes=''.join(satellites)
    points=earth_points[0] if earth_points else ''
    bus_points=''.join(satellite_points)
    return f'''<svg class="bvn-svg" viewBox="55 5 700 510" role="img" aria-label="{eyebrow}. {desc}" xmlns="http://www.w3.org/2000/svg">
    <defs><clipPath id="bvg-world-clip" clipPathUnits="userSpaceOnUse"><circle cx="430" cy="260" r="198"/></clipPath><radialGradient id="bvn-glow"><stop stop-color="#233553" stop-opacity=".66"/><stop offset="1" stop-color="#101925" stop-opacity="0"/></radialGradient></defs>
    <ellipse cx="430" cy="260" rx="285" ry="220" fill="url(#bvn-glow)"/>
    <g>{orbit}</g><circle cx="430" cy="260" r="198" class="bvn-sphere"/>
    <g clip-path="url(#bvg-world-clip)"><g transform="rotate(-23.4 430 260)">{mesh}</g></g><g transform="rotate(-23.4 430 260)"><path d="M430 36 V484" stroke="#8ca0b8" stroke-width=".9" stroke-dasharray="3 7" opacity=".35"/></g>
    <g>{signals}</g><g>{orbit_nodes}</g><g>{bus_points}</g><g>{points}</g>
    <g transform="translate(430 260)" class="bvg-reference-reticle" fill="none" stroke="#d69bb0" stroke-width="1" opacity=".72"><circle r="18" stroke-dasharray="2 5"/><circle r="9"/><path d="M -23 0 H -14 M 14 0 H 23 M 0 -23 V -14 M 0 14 V 23"/><circle r="2.5" fill="#f0b2c4"/></g>
    </svg>'''

def evidence_network_html(lang,title=None,intro=None):
    eyebrow,headline,desc,records,models,reference,review,note=map(escape,COPY.get(lang,COPY['en']))
    main_title=escape(title) if title else headline
    main_intro=escape(intro) if intro else desc
    return f'''<section class="bvn-feature" aria-label="{eyebrow}">
      <div class="bvn-copy"><span class="bvn-eyebrow">{eyebrow}</span><h1>{main_title}</h1><span class="bvn-author">Çağdaş İNAL</span><p>{main_intro}</p>
      <ul class="bvn-legend"><li><span class="bvn-key bvn-key-record" aria-hidden="true"></span>{records}</li><li><span class="bvn-key bvn-key-model" aria-hidden="true"></span>{models}</li><li><span class="bvn-key bvn-key-reference" aria-hidden="true"></span>{reference}</li><li><span class="bvn-key bvn-key-review" aria-hidden="true"></span>{review}</li></ul>
      <p class="bvn-disclaimer">{note}</p></div>
      <div class="bvn-visual">{evidence_svg(lang)}{globe_html(lang)}</div></section>'''
