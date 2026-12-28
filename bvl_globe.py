"""Local progressive enhancement for the BVL home hero, independent of model execution."""
from html import escape
from pathlib import Path

ASSETS=Path(__file__).with_name("inal_globe")
SCRIPTS=("d3-array.min.js","d3-geo.min.js","topojson-client.min.js","world-atlas.js","globe.js")
COPY={
 "en":("Interactive globe","Drag, touch or use arrow keys. Home resets the view.","Pause rotation","Play rotation","Reset view","Geographic illustration · Natural Earth · not live research data"),
 "tr":("Etkileşimli dünya","Sürükleyin, dokunun veya ok tuşlarını kullanın. Home görünümü sıfırlar.","Dönüşü duraklat","Dönüşü başlat","Görünümü sıfırla","Coğrafi gösterim · Natural Earth · canlı araştırma verisi değildir"),
 "ko":("인터랙티브 지구본","드래그, 터치 또는 방향키로 회전하세요. Home 키로 초기화합니다.","회전 일시 정지","회전 시작","보기 초기화","지리적 시각화 · Natural Earth · 실시간 연구 데이터 아님"),
 "fr":("Globe interactif","Faites glisser, touchez ou utilisez les flèches. La touche Début réinitialise la vue.","Mettre en pause","Lancer la rotation","Réinitialiser la vue","Illustration géographique · Natural Earth · pas de données de recherche en direct"),
 "zh":("交互式地球","拖动、触摸或使用方向键旋转。Home 键重置视图。","暂停旋转","开始旋转","重置视图","地理示意 · Natural Earth · 非实时研究数据")
}
def globe_html(lang):
    label,hint,pause,play,reset,note=map(lambda s:escape(s,quote=True),COPY.get(lang,COPY["en"]))
    return (f'<div class="bvl-ig" data-bvl-ig-root data-label="{label}" data-hint="{hint}" '
            f'data-pause="{pause}" data-play="{play}" hidden>'
            f'<div class="bvl-ig-stage"></div><div class="bvl-ig-controls">'
            f'<button type="button" data-ig-toggle aria-pressed="false">{play}</button>'
            f'<button type="button" data-ig-reset>{reset}</button></div>'
            f'<p class="bvl-ig-hint">{hint}</p><p class="bvl-ig-note">{note}</p></div>')

def globe_head():
    """Embed pinned local assets only, matching existing Gradio head strategy."""
    css=(ASSETS/"globe.css").read_text(encoding="utf-8")
    scripts=[]
    for name in SCRIPTS:
        source=(ASSETS/name).read_text(encoding="utf-8")
        # Static audited text; reject an HTML-closing sequence rather than interpolating it.
        if "</script" in source.lower():
            raise ValueError(f"Unsafe script terminator in {name}")
        scripts.append("<script>"+source+"</script>")
    return "<style>"+css+"</style>"+"".join(scripts)
