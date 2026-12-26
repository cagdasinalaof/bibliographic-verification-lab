"""Original rough cartographic silhouette, not geographic data or real network."""
from math import cos,sin,pi
# Stylised hand-drawn coarse polygons in longitude/latitude coordinates.
LAND=[
[(-168,66),(-143,72),(-123,65),(-96,73),(-60,58),(-51,48),(-65,43),(-81,29),(-84,18),(-97,16),(-104,24),(-116,32),(-126,43),(-140,57)],
[(-82,12),(-64,10),(-48,0),(-35,-9),(-44,-24),(-57,-38),(-69,-54),(-76,-31),(-80,-12)],
[(-62,60),(-44,61),(-22,76),(-30,83),(-50,81),(-67,72)],
[(-11,36),(-13,49),(-2,59),(21,70),(38,65),(48,58),(41,48),(29,39),(18,37),(11,44),(0,43)],
[(-17,35),(9,37),(34,31),(43,13),(51,10),(40,-13),(35,-31),(18,-35),(7,-26),(-3,-11),(-13,4),(-17,16)],
[(28,39),(37,63),(61,74),(100,76),(130,68),(174,64),(165,49),(144,45),(131,31),(117,20),(111,8),(98,13),(83,8),(75,22),(62,23),(53,29),(45,12),(35,18)],
[(68,24),(89,26),(95,20),(82,7),(76,7)],
[(96,17),(111,21),(122,8),(117,0),(131,-8),(115,-9),(102,4)],
[(112,-11),(139,-10),(154,-24),(149,-37),(130,-41),(115,-31)],
[(165,-34),(179,-40),(173,-47),(166,-45)],
[(43,-12),(51,-13),(49,-26),(44,-25)],
[(130,33),(140,45),(145,42),(140,33)]
]
def inside(x,y,polygon):
    result=False
    for i,(a,b) in enumerate(polygon):
        c,d=polygon[i-1]
        if (b>y)!=(d>y) and x<(c-a)*(y-b)/(d-b)+a:result=not result
    return result

def world_groups(cx=430,cy=260,r=198):
    groups=[]
    # For a fixed longitude, x=R cos(latitude) sin(longitude+phase), y=-R sin(latitude).
    # Only horizontal scale changes: a true orthographic rotation about north–south axis.
    for lon in range(-180,180,4):
        theta=(lon-28)*pi/180
        sx=sin(theta);depth=cos(theta)
        opacity=.16 if depth<0 else .42+.50*max(0,depth)
        shift=-((lon-28)%360)/360*72
        parts=[]
        if lon%20==0:
            parts.append(f'<path class="bvg-meridian" d="M0 {-r} A{r} {r} 0 0 1 0 {r}" fill="none" stroke="#697f9d" stroke-width="1" vector-effect="non-scaling-stroke"/>')
        dots=[]
        for lat in range(-66,79,4):
            if any(inside(lon,lat,p) for p in LAND):
                phi=lat*pi/180; x=r*cos(phi);y=-r*sin(phi)
                dots.append(f"M{x:.2f} {y:.2f} h.001")
        if dots:
            parts.append(f'<path class="bvg-land" d="{" ".join(dots)}" stroke="#9bb0c8" stroke-width="2.1" stroke-linecap="round" vector-effect="non-scaling-stroke" fill="none"/>')
        if parts:
            groups.append(f'<g class="bvg-longitude" style="--phase:{shift:.3f}s;--sx:{sx:.5f};--depth:{opacity:.3f}" transform="scale({sx:.5f} 1)" opacity="{opacity:.3f}"><rect x="0" y="{-r}" width="{r}" height="{2*r}" fill="transparent" pointer-events="none"/>'+''.join(parts)+'</g>')
    latitude=[]
    for deg in [-75,-60,-45,-30,-15,0,15,30,45,60,75]:
        phi=deg*pi/180; y=cy-r*sin(phi); x=r*cos(phi)
        latitude.append(f'<path d="M{cx-x:.2f} {y:.2f} H{cx+x:.2f}" stroke="#6c819c" stroke-width=".7" opacity="{.53 if deg==0 else .30}"/>')
    return ''.join(latitude)+f'<g transform="translate({cx} {cy})">'+''.join(groups)+'</g>'
