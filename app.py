import spaces
import gradio as gr
import numpy as np
import tensorflow as tf
import base64
import io
import csv
import html
import tempfile
import os
from datetime import datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo
from PIL import Image, ImageOps

ACCURACY = "77.93%"

with tf.device('/CPU:0'):
    model = tf.keras.models.load_model('best_skin_model.h5')
    model.predict(np.zeros((1, 224, 224, 3), dtype='float32'), verbose=0)

class_names = ['Actinic Keratoses', 'Basal Cell Carcinoma', 'Benign Keratosis', 'Dermatofibroma',
               'Melanocytic Nevi', 'Melanoma', 'Vascular Lesions']

LOW = ('Likely Benign', '#047857')
HIGH = ('High Risk - See a Doctor', '#b91c1c')
MEDIUM = ('Medium Risk - Get Checked', '#b45309')
risk_info = dict(zip(class_names, [MEDIUM, HIGH, LOW, LOW, LOW, HIGH, LOW]))


# Required by ZeroGPU. Never called.
@spaces.GPU(duration=10)
def dummy():
    pass


def thumb(image):
    buf = io.BytesIO()
    ImageOps.fit(image, (180, 180)).save(buf, format='JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def bar(label, pct):
    return (f"<div class='bar'><span>{label}</span><div class='track'><i style='width:{pct:.1f}%'></i></div>"
            f"<b>{pct:.0f}%</b></div>")


def badge(h):
    return f"<span class='badge' style='color:{h['color']}'>{h['risk']}</span>"


def empty(title, text):
    return f"<h2>{title}</h2><div class='card empty'>{text}</div>"


def gallery_html(history):
    if not history:
        return empty("Gallery", "No photos yet. Upload one on the Predict page.")
    items = "".join(
        f"<div class='tile'><img src='{h['img']}'><b>{h['name']}</b><span>{h['conf']}%</span></div>"
        for h in history)
    return f"<h2>Gallery</h2><div class='grid3'>{items}</div>"


def dashboard_html(history):
    total = len(history)
    avg = round(sum(h['conf'] for h in history) / total) if total else 0
    high = sum(h['risk'] == HIGH[0] for h in history)
    stats = [(total, 'Total scans'), (f'{avg}%', 'Average confidence'),
             (high, 'High risk results'), (ACCURACY, 'Model accuracy')]
    boxes = "".join(f"<div class='card stat'><b>{v}</b><span>{t}</span></div>" for v, t in stats)
    rows = "".join(bar(n, 100 * sum(h['name'] == n for h in history) / max(total, 1)) for n in class_names)
    levels = [(t, sum(h['risk'].startswith(k) for h in history)) for t, k in
              (('High risk', 'High'), ('Medium / not sure', ('Medium', 'Not Sure')), ('Likely benign', 'Likely'))]
    risks = "".join(bar(t, 100 * c / max(total, 1)) for t, c in levels)
    latest = f"<div class='card'><strong>Latest scan</strong><p>{history[0]['name']}, {history[0]['conf']}% ({history[0]['when']})</p></div>" if history else ""
    extra = f"<div class='card'><strong>Risk summary</strong>{risks}</div>{latest}"
    return f"<h2>Dashboard</h2><div class='grid2'>{boxes}</div><div class='card'><strong>Scans by condition</strong>{rows}</div>" + extra


def results_html(history):
    if not history:
        return empty("Results", "No reports yet. Upload a photo on the Predict page.")
    out = "<h2>Results</h2>"
    for i, h in enumerate(history):
        rows = "".join(bar(n, p) for n, p in h['all'])
        out += (f"<details class='card' {'open' if i == 0 else ''}><summary><img src='{h['img']}'><div><b>{h['name']}</b>"
                f"<small>{h['when']}</small>{badge(h)}</div><em>{h['conf']}%</em></summary>{rows}"
                f"<p>📝 {html.escape(h.get('note', 'No note'))}</p><p class='note'>Model accuracy {ACCURACY}. This is not a medical diagnosis.</p></details>")
    return out


def result_card(h):
    rows = "".join(bar(n, p) for n, p in h['all'][:4])
    warn = "<p class='warn'>Low confidence. Retake a clear photo or see a doctor.</p>" if h['conf'] < 60 else ""
    return f"""<div class='head'><b class='tag'>✦ AI RESULT</b><span class='done'>✓ Analysis Complete</span></div>
<div class='main'><img src='{h['img']}'><div><strong>{h['name']}</strong>
<p><em>{h['conf']}%</em> Confidence</p>{badge(h)}</div></div>{warn}{rows}"""


def share_html(h):
    text = (f"OncoSkin AI result: {h['name']} ({h['conf']}%), {h['risk']}. "
            f"Model accuracy {ACCURACY}. This is not a medical diagnosis.")
    return f"<a class='share' title='Share on WhatsApp' target='_blank' rel='noopener' href='https://wa.me/?text={quote(text)}'>↗</a>"


def predict_app(image, history):
    # outputs: result, card, share, camera, history, gallery, dashboard, results
    if image is None:
        return [gr.update(), gr.update(), gr.update(), gr.update(), history,
                gr.update(), gr.update(), gr.update()]
    image = image.convert('RGB')
    arr = np.array(image.resize((224, 224))).astype('float32') / 255.0
    batch = np.stack([arr, arr[:, ::-1, :], arr[::-1, :, :], arr[::-1, ::-1, :]])
    with tf.device('/CPU:0'):
        preds = model.predict(batch, verbose=0).mean(axis=0)

    order = np.argsort(preds)[::-1]
    name = class_names[order[0]]
    conf = round(float(preds[order[0]]) * 100)
    risk, color = risk_info[name]
    if conf < 60 and risk == LOW[0]:
        risk, color = 'Not Sure - Get Checked', MEDIUM[1]
    item = {'name': name, 'conf': conf, 'risk': risk, 'color': color, 'img': thumb(image),
            'when': datetime.now(ZoneInfo('Asia/Karachi')).strftime('%d %b, %I:%M %p'),
            'all': [(class_names[i], float(preds[i]) * 100) for i in order]}
    history = ([item] + history)[:30]
    return [gr.update(visible=True), result_card(item), share_html(item), gr.update(visible=False),
            history, gallery_html(history), dashboard_html(history), results_html(history)]


def predict_file(path, history):
    if os.path.getsize(path) > 10 * 1024 * 1024:
        gr.Warning("File is larger than 10MB. Please choose a smaller photo.")
        return predict_app(None, history)
    try:
        image = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    except Exception:
        gr.Warning("This file could not be read. Please use a JPG or PNG photo.")
        return predict_app(None, history)
    return predict_app(image, history)


def toggle(which, opened, text):
    if opened == which:
        return gr.update(visible=False), ""
    return gr.update(value=f"<div class='card'>{text}</div>", visible=True), which


def notify(history, opened):
    last = f"Last scan: <b>{history[0]['name']}</b> ({history[0]['conf']}%), {history[0]['when']}" if history else "No scans yet."
    return toggle('bell', opened, f"<strong>🔔 Notifications</strong><p>{last}</p><p>Reminder: check your skin once a month.</p>")


def doctor_advice(opened):
    return toggle('doctor', opened, "<strong>👩‍⚕️ When to see a dermatologist</strong><p>See a doctor if a spot changes size, shape or colour, itches, bleeds or does not heal.</p>")


def make_csv(history):
    if not history:
        return gr.update(value=None, visible=False)
    f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.csv', prefix='oncoskin_', newline='', encoding='utf-8')
    with f:
        w = csv.writer(f)
        w.writerow(['Date', 'Result', 'Confidence %', 'Risk', 'Model accuracy'])
        w.writerows([h['when'], h['name'], h['conf'], h['risk'], ACCURACY] for h in history)
    return gr.update(value=f.name, visible=True)


def clear_history():
    return [[], gallery_html([]), dashboard_html([]), results_html([]), gr.update(visible=False)]


def filter_gallery(history, choice, by_conf=False):
    if by_conf:
        history = sorted(history, key=lambda h: h['conf'], reverse=True)
    if choice == 'All':
        return gallery_html(history)
    found = [h for h in history if h['name'] == choice]
    return gallery_html(found) if found else empty("Gallery", "No scans for this condition yet.")


def compare_html(history):
    if len(history) < 2:
        return "<div class='card empty'>Scan two photos to compare them.</div>"
    cells = "".join(f"<div class='tile'><img src='{h['img']}'><b>{h['name']}</b><span>{h['conf']}%</span><br>{h['when']}</div>"
                    for h in history[:2])
    return f"<div class='card'><strong>Latest two scans</strong><div class='grid2'>{cells}</div></div>"


def tag_latest(history, place):
    if not history or not place:
        gr.Warning("Scan a photo and choose a body area first.")
        return history, results_html(history)
    first = dict(history[0])
    first['when'] = first['when'].split(' • ')[0] + ' • ' + place
    history = [first] + history[1:]
    return history, results_html(history)


def delete_latest(history):
    history = history[1:]
    return history, dashboard_html(history), results_html(history), gr.update(visible=False)


def symptom_advice(chosen):
    if not chosen:
        return ""
    return "**Please see a dermatologist soon**, even if a scan says likely benign."


def reminder_file():
    path = os.path.join(tempfile.gettempdir(), 'skin_check_reminder.ics')
    start = datetime.now(ZoneInfo('Asia/Karachi')).strftime('%Y%m%dT100000')
    lines = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//OncoSkin AI//EN', 'BEGIN:VEVENT', 'UID:skin-check@oncoskin',
             f'DTSTAMP:{start}', f'DTSTART:{start}', 'RRULE:FREQ=MONTHLY', 'SUMMARY:Monthly skin self-check',
             'END:VEVENT', 'END:VCALENDAR']
    with open(path, 'w', newline='') as f:
        f.write('\r\n'.join(lines))
    return path


INFO_TEXT = dict(zip(class_names, [
    "Rough, scaly patch from sun damage. It can turn into skin cancer, so get it checked.",
    "The most common skin cancer. It usually grows slowly but needs treatment.",
    "A harmless growth that often looks waxy or stuck on.",
    "A harmless, firm small bump, often on the legs.",
    "Common moles. Usually harmless, but watch for changes.",
    "The most serious of these. It can spread, so early treatment matters.",
    "Spots made of blood vessels, mostly harmless. Get bleeding ones checked."]))
TIPS = ["Wear sunscreen even on cloudy days.", "Check your back with a mirror or ask someone to help.",
        "Photograph a mole in the same light each month.", "Stay in the shade at midday.",
        "Do not forget sunscreen on ears and neck.", "A hat protects your face and scalp.",
        "A new or changing spot is worth showing a doctor."]


def welcome():
    now = datetime.now(ZoneInfo('Asia/Karachi'))
    hello = 'Good morning' if 4 <= now.hour < 12 else 'Good afternoon' if 12 <= now.hour < 17 else 'Good evening'
    return f"<div class='card hero'><b>{hello} 👋</b><br>Today's tip: {TIPS[now.weekday()]}</div>"


def risk_check(chosen):
    if not chosen:
        return ""
    return f"**{len(chosen)} risk factor(s) selected.** Protect your skin from the sun and ask a doctor about regular skin checks."


def exam_progress(done):
    return f"**{len(done)} of 6 areas checked.**"


def save_note(history, note):
    if not history or not note.strip():
        gr.Warning("Scan a photo and write a note first.")
        return history, results_html(history)
    history = [dict(history[0], note=note.strip()[:200])] + history[1:]
    return history, results_html(history)


def make_summary(history):
    if not history:
        return gr.update(value=None, visible=False)
    f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt', prefix='doctor_summary_', encoding='utf-8')
    with f:
        f.write(f"OncoSkin AI - summary for my doctor\nModel accuracy: {ACCURACY}. Not a medical diagnosis.\n\n")
        for h in history:
            f.write(f"{h['when']}: {h['name']} ({h['conf']}%), {h['risk']}. Note: {h.get('note', '-')}\n")
    return gr.update(value=f.name, visible=True)


def doctor_toggle(opened):
    show = opened != 'doctor'
    return gr.update(visible=False), gr.update(visible=show), 'doctor' if show else ''


PAGES = ["Predict", "Gallery", "Dashboard", "Results", "About"]


def show_page(page):
    return [gr.update(visible=(page == p)) for p in PAGES]


def icon(paths, color='black'):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{color}' "
           f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{paths}</svg>")
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


SCAN = "<path d='M3 8V5a2 2 0 012-2h3M16 3h3a2 2 0 012 2v3M21 16v3a2 2 0 01-2 2h-3M8 21H5a2 2 0 01-2-2v-3M7 12h10'/>"
PHOTO = "<rect x='3' y='3' width='18' height='18' rx='3'/><circle cx='9' cy='9' r='2'/><path d='M21 16l-5-5L5 21'/>"
CAMERA = "<path d='M4 8h3l2-3h6l2 3h3v11H4z'/><circle cx='12' cy='13' r='3.5'/>"
GRID = "<path d='M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z'/>"
DOC = "<rect x='4' y='3' width='16' height='18' rx='3'/><path d='M8 8h8M8 12h8M8 16h5'/>"
INFO = "<circle cx='12' cy='12' r='9'/><path d='M12 11v6M12 7h.01'/>"

css = """
body, .gradio-container {background:#f8f4eb !important;}
.gradio-container {--body-text-color:#1d1c18; --block-background-fill:transparent; --block-border-width:0px;
  max-width:520px !important; margin:auto !important; padding:18px 16px 130px !important; color:#1d1c18 !important;}
.gradio-container h2, .gradio-container strong, .gradio-container p, .gradio-container summary b {color:#1d1c18;}
.card, #result {background:#fbf8f1 !important; border:1px solid #eadfca !important; border-radius:22px !important; padding:16px !important; margin-bottom:12px; box-shadow:0 6px 20px rgba(120,90,30,.07);}
.empty {text-align:center; color:#746e64;}
#drop {background:#f7efe4 !important; border:2px dashed #c3a05c; border-radius:24px; padding:18px 14px !important; align-items:center;}
#browse {background:#191919 !important; color:#fff !important; border:none !important; border-radius:30px !important; width:220px !important; margin:auto; min-height:48px; font-weight:700;}
#cam, #gal {background:#fff !important; color:#1d1c18 !important; border:1px solid #eadfca !important; border-radius:16px !important; white-space:pre-line; text-align:left; font-size:13px !important; min-height:66px; gap:10px; min-width:0 !important;}
#cam::before, #gal::before {content:''; width:28px; height:28px; flex:none; background:#c3a05c; -webkit-mask:var(--i) center/contain no-repeat; mask:var(--i) center/contain no-repeat;}
.head, .main {display:flex; justify-content:space-between; align-items:center; gap:14px;}
.tag {color:#9a7730; font-size:13px;} .done {background:#f3e9d6; color:#9a7730; padding:5px 10px; border-radius:10px; font-size:12px;}
.main {justify-content:flex-start; margin:14px 0 6px;} .main img {width:100px; height:100px; border-radius:16px;}
.main strong {font-size:18px;} .main p {margin:2px 0 5px;} .main em {font-style:normal; font-size:30px; font-weight:800; color:#9a7730;}
.badge {display:inline-block; background:#f3eee4; padding:3px 10px; border-radius:9px; font-size:12px; font-weight:700;}
.bar {display:flex; align-items:center; gap:10px; margin-top:11px; font-size:12px;} .bar span {width:130px;} .bar b {width:36px; text-align:right;}
.track {flex:1; height:8px; border-radius:9px; background:#ede6de; overflow:hidden;} .track i {display:block; height:100%; border-radius:9px; background:#c3a05c;}
.warn {color:#b45309 !important; font-size:12px;} .note {color:#746e64 !important; font-size:12px; text-align:center;}
#actions {align-items:center; flex-wrap:nowrap;}
#report {background:#f3e9d6 !important; color:#9a7730 !important; border:none !important; border-radius:14px !important; font-weight:700; min-height:46px;}
.share {display:grid; place-items:center; width:46px; height:46px; margin-left:auto; background:#191919; color:#fff !important; border-radius:14px; font-size:22px; text-decoration:none !important;}
#banner {background:#f7efe4 !important; color:#1d1c18 !important; border:1px solid #e5d3ae !important; border-radius:18px !important; white-space:pre-line; text-align:left; font-size:13px !important; padding:14px !important;}
.grid2 {display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px;} .grid2 .card {margin:0;}
.stat {text-align:center;} .stat b {display:block; font-size:28px; color:#9a7730;} .stat span {font-size:12px; color:#746e64;}
.grid3 {display:grid; grid-template-columns:repeat(3,1fr); gap:10px;}
.tile {text-align:center; font-size:11px;} .tile img {width:100%; aspect-ratio:1; border-radius:16px;} .tile b {display:block;} .tile span {color:#9a7730;}
summary {display:flex; align-items:center; gap:12px; cursor:pointer; list-style:none;} summary img {width:58px; height:58px; border-radius:14px;}
summary div {flex:1;} summary b, summary small {display:block;} summary small {color:#746e64;} summary em {font-style:normal; font-weight:800; color:#9a7730; font-size:19px;}
#nav {color-scheme:light; position:fixed !important; bottom:0 !important; left:50% !important; transform:translateX(-50%); width:100% !important; max-width:520px !important; background:#fbf8f1 !important; border-top:1px solid #eadfca !important; border-radius:22px 22px 0 0 !important; padding:8px !important; z-index:999; box-shadow:0 -6px 24px rgba(15,39,71,.1) !important;}
#nav .wrap {display:flex !important; flex-wrap:nowrap !important; gap:4px !important;}
#nav label {flex:1 1 0 !important; min-width:0 !important; display:flex !important; flex-direction:column !important; align-items:center !important; gap:4px; margin:0 !important; background:transparent !important; border:none !important; box-shadow:none !important; border-radius:16px !important; padding:9px 2px !important; cursor:pointer;}
#nav label span {color:#746e64 !important; font-size:11px !important; font-weight:700; margin:0 !important; padding:0 !important;}
#nav label::before {content:''; width:22px; height:22px; background:#746e64; -webkit-mask:var(--i) center/contain no-repeat; mask:var(--i) center/contain no-repeat;}
#nav label.selected {background:#f3e9d6 !important;} #nav label.selected::before {background:#9a7730;} #nav label.selected span {color:#9a7730 !important;}
#nav input {position:absolute; opacity:0; width:1px; height:1px;} #nav label:focus-within {outline:2px solid #c3a05c;}
footer {display:none !important;}
.gradio-container h2, .main strong, .main em {font-family:'Cormorant Garamond',Georgia,serif !important;}
"""
css += f"#cam {{--i:{icon(CAMERA)};}} #gal {{--i:{icon(PHOTO)};}}\n"
SHIELD = "<path d='M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6z'/><path d='M8.5 12l2.5 2.5 4.5-5'/>"
css += f"#banner {{--shield:{icon(SHIELD)};}}\n"
for n, paths in enumerate([SCAN, PHOTO, GRID, DOC, INFO], 1):
    css += f"#nav label:nth-of-type({n}) {{--i:{icon(paths)};}}\n"

css += """
html, body, gradio-app {height:auto !important; min-height:0 !important; overflow-x:hidden !important; overflow-y:auto !important; background:#f8f4eb !important;}
.gradio-container {height:auto !important; min-height:0 !important; overflow:visible !important; width:100% !important; padding:14px 12px 120px !important;}
.gradio-container main, .gradio-container .wrap.contain, .gradio-container .contain {padding:0 !important; min-height:0 !important;}
#drop {touch-action:pan-y;}
#cam, #gal {flex-direction:column !important; justify-content:center; align-items:center; text-align:center !important; line-height:1.35; padding:10px 6px !important; gap:5px;}
"""

css += """
.gradio-container .app, .gradio-container .fillable, .gradio-container main {padding-left:0 !important; padding-right:0 !important; margin-left:0 !important; margin-right:0 !important; max-width:100% !important;}
.gradio-container {box-sizing:border-box; padding-left:14px !important; padding-right:14px !important;}
/* Direct link: the app scrolls inside the visible screen */
html.direct, html.direct body {height:100% !important; overflow:hidden !important;}
html.direct .gradio-container {position:fixed !important; top:0; bottom:0; left:0; right:0; overflow-y:auto !important; -webkit-overflow-scrolling:touch; padding-bottom:130px !important;}
html.direct .gradio-container > * {flex-shrink:0 !important;}
"""
JS = """() => {
  const light = () => document.querySelectorAll('.dark').forEach(e => e.classList.remove('dark'));
  light();
  new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ['class']});
  const root = document.documentElement;
  if (window.self === window.top) { root.classList.add('direct'); return; }
  root.classList.add('framed');
}"""

css += """
#topbar {flex-wrap:nowrap !important; align-items:center; gap:8px !important;}
#topbar > :first-child {flex:1 1 0 !important; min-width:0 !important;}
#bell, #doctor {flex:0 0 40px !important; width:40px !important; min-width:40px !important; height:40px; padding:0 !important; border-radius:50% !important; border:1px solid #d9c397 !important; background:#f3e9d6 !important; font-size:19px !important;}
#drop {padding-top:12px !important;}
html.framed #nav {position:static !important; transform:none !important; width:100% !important; max-width:100% !important; border-radius:22px !important; margin-top:12px;}
html.framed .gradio-container {padding-bottom:16px !important;}
"""

css += """
#banner {background:transparent !important; border:none !important; box-shadow:none !important; color:#746e64 !important; width:100% !important; display:flex !important; justify-content:center; align-items:center; gap:6px; text-align:center !important; font-size:11.5px !important; font-weight:400 !important; line-height:1.4; padding:4px 0 !important; min-height:0 !important;}
#banner::before {content:""; flex:none; width:16px; height:16px; background:#c3a05c; -webkit-mask:var(--shield) center/contain no-repeat; mask:var(--shield) center/contain no-repeat;}
"""

css += """
#clear {background:#fbf8f1 !important; color:#b91c1c !important; border:1px solid #eadfca !important; border-radius:14px !important;}
"""

css += """
.hero {padding:11px 14px !important; font-size:13px; background:linear-gradient(120deg,#f3e9d6,#fbf8f1) !important;}
.chips {display:flex; flex-wrap:wrap; gap:6px;} .chips span {border:1px solid #e5d3ae; background:#fbf8f1; border-radius:20px; padding:5px 10px; font-size:11px; color:#1d1c18;}
#quick {flex-wrap:nowrap !important; gap:8px !important;} #quick button {flex:1 1 0; min-width:0 !important; background:#fbf8f1 !important; color:#1d1c18 !important; border:1px solid #c3a05c !important; border-radius:14px !important; font-size:12px !important; padding:9px 4px !important;}
"""

css += """
:root, .dark, .gradio-container, .dark .gradio-container {color-scheme:light !important; --body-background-fill:#f8f4eb !important; --background-fill-primary:#fbf8f1 !important; --background-fill-secondary:#f7efe4 !important; --block-background-fill:#fbf8f1 !important; --panel-background-fill:#fbf8f1 !important; --input-background-fill:#ffffff !important; --body-text-color:#1d1c18 !important; --body-text-color-subdued:#746e64 !important; --block-label-text-color:#1d1c18 !important; --block-title-text-color:#1d1c18 !important; --block-info-text-color:#746e64 !important; --block-label-background-fill:#fbf8f1 !important; --border-color-primary:#eadfca !important; --input-border-color:#eadfca !important; --checkbox-background-color:#ffffff !important; --checkbox-background-color-selected:#9a7730 !important; --checkbox-border-color:#c3a05c !important; --checkbox-label-background-fill:#fbf8f1 !important; --checkbox-label-background-fill-hover:#f3e9d6 !important; --checkbox-label-background-fill-selected:#f3e9d6 !important; --checkbox-label-text-color:#1d1c18 !important; --checkbox-label-text-color-selected:#1d1c18 !important; }
ul.options, ul.options li {background:#ffffff !important; color:#1d1c18 !important;}
input, textarea, select {color:#1d1c18 !important;}
.gradio-container .column {gap:8px !important;}
.gradio-container .hero {margin-bottom:0 !important;}
"""

AVATAR = "data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20width%3D%2796%27%20height%3D%2796%27%20viewBox%3D%270%200%2096%2096%27%3E%3Crect%20width%3D%2796%27%20height%3D%2796%27%20fill%3D%27%23f3e9d6%27/%3E%3Cpath%20d%3D%27M48%208C26%208%2019%2025%2020%2045c1%2015-3%2024-7%2030%209%205%2019%204%2024%200h22c5%204%2015%205%2024%200-4-6-8-15-7-30C77%2025%2070%208%2048%208z%27%20fill%3D%27%233b2418%27/%3E%3Cpath%20d%3D%27M12%2096c2-18%2016-25%2036-25s34%207%2036%2025z%27%20fill%3D%27%23ffffff%27/%3E%3Cpath%20d%3D%27M37%2072l11%2018%2011-18z%27%20fill%3D%27%234f8f8b%27/%3E%3Cpath%20d%3D%27M41%2058h14v13c-3%206-11%206-14%200z%27%20fill%3D%27%23e2ab85%27/%3E%3Cellipse%20cx%3D%2748%27%20cy%3D%2742%27%20rx%3D%2721%27%20ry%3D%2724%27%20fill%3D%27%23f0bf9a%27/%3E%3Cpath%20d%3D%27M26%2043C24%2022%2035%2015%2049%2015s24%209%2021%2029c-6-4-11-11-13-18C51%2034%2040%2034%2030%2034L26%2043z%27%20fill%3D%27%233b2418%27/%3E%3Cpath%20d%3D%27M34%2038q5-3%2010%200M53%2038q5-3%2010%200%27%20stroke%3D%27%233b2418%27%20stroke-width%3D%271.8%27%20fill%3D%27none%27%20stroke-linecap%3D%27round%27/%3E%3Ccircle%20cx%3D%2739%27%20cy%3D%2744%27%20r%3D%272.6%27%20fill%3D%27%232a1a12%27/%3E%3Ccircle%20cx%3D%2758%27%20cy%3D%2744%27%20r%3D%272.6%27%20fill%3D%27%232a1a12%27/%3E%3Ccircle%20cx%3D%2734%27%20cy%3D%2752%27%20r%3D%273.5%27%20fill%3D%27%23e8927c%27%20opacity%3D%27.45%27/%3E%3Ccircle%20cx%3D%2763%27%20cy%3D%2752%27%20r%3D%273.5%27%20fill%3D%27%23e8927c%27%20opacity%3D%27.45%27/%3E%3Cpath%20d%3D%27M48.5%2045v7h-2.5%27%20stroke%3D%27%23c98d68%27%20stroke-width%3D%271.4%27%20fill%3D%27none%27%20stroke-linecap%3D%27round%27/%3E%3Cpath%20d%3D%27M41%2056q7%206%2014%200%27%20stroke%3D%27%23b4524a%27%20stroke-width%3D%272.2%27%20fill%3D%27none%27%20stroke-linecap%3D%27round%27/%3E%3Cpath%20d%3D%27M34%2074c-3%209%200%2015%206%2015M62%2074v11%27%20stroke%3D%27%23555e66%27%20stroke-width%3D%272.2%27%20fill%3D%27none%27%20stroke-linecap%3D%27round%27/%3E%3Ccircle%20cx%3D%2762%27%20cy%3D%2787%27%20r%3D%273.5%27%20fill%3D%27%23c3a05c%27/%3E%3C/svg%3E"
css += "#doctor {background:url(" + AVATAR + ") center/cover no-repeat !important; font-size:0 !important;}\n"

header = """
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;1,600&display=swap">
<div style="display:flex;align-items:center;gap:8px;width:100%">
<div style="flex:none;width:52px;height:52px;border-radius:50%;border:1.5px solid #c3a05c;display:grid;place-items:center">
<svg width="33" height="33" viewBox="0 0 24 24" fill="none" stroke="#b08d45" stroke-width="1.5" stroke-linecap="round"><path d="M5 8a8 8 0 0114 0M4 13c0-10 16-10 16 0v3M7 19c1-2 1-4 1-6 0-5 8-5 8 0 0 3 0 5-1 8M11 21c1-3 1-5 1-8"/></svg></div>
<div style="flex:1 1 0;min-width:0">
<div style="font-family:'Cormorant Garamond',Georgia,serif;font-weight:600;font-size:clamp(24px,7.5vw,36px);line-height:1;white-space:nowrap;color:#1d1c18">OncoSkin <span style="color:#b08d45">AI</span></div>
<div style="font-size:11px;color:#746e64;margin-top:4px">Early detection, peace of mind</div></div>
</div>
"""

headline = """
<div style="font-family:'Cormorant Garamond',Georgia,serif;font-weight:600;font-size:clamp(30px,9vw,38px);line-height:1.05;color:#1d1c18;margin-top:0">Skin Health,<br>Intelligently <i style="color:#b08d45">Checked.</i></div>
<div style="color:#5c574f;font-size:14px;margin-top:8px">Upload a clear photo of your skin lesion for AI-powered analysis.</div>
"""

upload_intro = f"""<div style="text-align:center">
<div style="width:76px;height:76px;margin:auto;border-radius:50%;background:#fff;box-shadow:0 6px 18px rgba(120,90,30,.15);
background-image:{icon(PHOTO, '#c3a05c').replace('"', "'")};background-size:44px;background-position:center;background-repeat:no-repeat"></div>
<div style="font-size:19px;font-weight:600;font-family:'Cormorant Garamond',Georgia,serif;color:#1d1c18;margin-top:12px">Upload Skin Photo</div>
<div style="color:#746e64;font-size:13px">JPG, PNG up to 10MB</div></div>"""

# The style attribute is double quoted, so the SVG url uses single quotes
about_html = f"""
<h2>About OncoSkin AI</h2>
<div class='card' style='line-height:2.1'>🧠 Deep learning model (TensorFlow / Keras)<br>🎯 {ACCURACY} accuracy<br>
🩺 7 skin conditions<br>🔒 History is kept for your current session only</div>
<div class='card'><strong>Conditions we detect</strong><p>{', '.join(class_names)}</p></div>
<div class='card'><strong>Limitations</strong><p>The model is wrong for roughly 1 in 5 photos. It always picks one of these 7 classes,
even if the photo is not of skin. If a spot changes, grows or bleeds, see a doctor whatever the result says.</p></div>
<p class='note'>For educational purposes only. Not a medical diagnosis.</p>
"""

with gr.Blocks(css=css, js=JS, title="OncoSkin AI", theme=gr.themes.Base()) as demo:
    history_state = gr.State([])

    with gr.Row(elem_id="topbar"):
        gr.HTML(header)
        bell = gr.Button("🔔", elem_id="bell", scale=0, min_width=40)
        doctor = gr.Button("👩‍⚕️", elem_id="doctor", scale=0, min_width=40)
    panel = gr.HTML(visible=False)
    panel_open = gr.State("")
    with gr.Column(visible=False) as doctor_panel:
        gr.HTML("<div class='card'><strong>👩‍⚕️ When to see a dermatologist</strong><p>See a doctor if a spot changes size, shape or colour, itches, bleeds or does not heal.</p></div>")
        gr.HTML("<div class='card'><strong>How it works</strong><p>1. Take a clear, close photo<br>2. Upload it<br>3. Read the result and show a doctor if worried</p></div>")
        with gr.Accordion("🩺 Symptom check", open=False):
            symptoms = gr.CheckboxGroup(['Bleeding', 'Itching or pain', 'Growing', 'Colour change', 'Not healing'], label="Does the spot have any of these?")
            advice = gr.Markdown()
        gr.HTML("<a class='card' style='display:block;text-align:center;color:#9a7730' target='_blank' rel='noopener' href='https://www.google.com/maps/search/dermatologist+near+me'>📍 Find a dermatologist near me</a>")
        gr.DownloadButton("📅 Add monthly skin-check reminder", value=reminder_file(), elem_id="report")
        with gr.Accordion("🌞 My risk factors", open=False):
            risks_in = gr.CheckboxGroup(['Fair skin', 'Past sunburns', 'Many moles', 'Family history of skin cancer', 'Outdoor work'], label="Select what applies")
            risks_out = gr.Markdown()
        with gr.Accordion("🪞 Monthly self-exam checklist", open=False):
            exam = gr.CheckboxGroup(['Face and scalp', 'Arms and hands', 'Chest and belly', 'Back', 'Legs', 'Feet and nails'], label="Tick each area you checked")
            exam_out = gr.Markdown()
        with gr.Accordion("☀️ Sun safety tips", open=False):
            gr.Markdown("- Use SPF 30 or higher and reapply every 2 hours outdoors.\n- Avoid strong midday sun.\n- Wear a hat and covering clothes.")
    with gr.Column(visible=True) as page_predict:
        hello = gr.HTML()
        gr.HTML(headline)
        with gr.Column(elem_id="drop"):
            gr.HTML(upload_intro)
            browse = gr.UploadButton("⬆ Browse Photos", file_types=['image'], elem_id="browse")
            banner = gr.Button("Early detection saves lives. Not a medical diagnosis.", elem_id="banner")
            with gr.Row(equal_height=True):
                cam_btn = gr.Button("Camera\nTake a photo", elem_id="cam")
                gal_btn = gr.UploadButton("Gallery\nChoose from device", file_types=['image'], elem_id="gal")
        camera = gr.Image(type='pil', sources=['webcam'], show_label=False, visible=False)
        with gr.Column(visible=False, elem_id="result") as result_box:
            card = gr.HTML()
            with gr.Row(elem_id="actions"):
                report = gr.Button("View Full Report →", elem_id="report", scale=4)
                share = gr.HTML()
    with gr.Column(visible=False) as page_gallery:
        pick = gr.Dropdown(['All'] + class_names, value='All', label="Filter by condition", elem_id="pick")
        order = gr.Checkbox(label="Sort by highest confidence")
        gallery_out = gr.HTML(gallery_html([]))
    with gr.Column(visible=False) as page_dashboard:
        dashboard_out = gr.HTML(dashboard_html([]))
    with gr.Column(visible=False) as page_results:
        results_out = gr.HTML(results_html([]))
        compare = gr.HTML(compare_html([]))
        place = gr.Dropdown(['Face', 'Neck', 'Arm', 'Hand', 'Chest', 'Back', 'Leg', 'Foot'], value=None, label="Body area of latest scan")
        tag = gr.Button("📌 Save body area", elem_id="report")
        remove = gr.Button("↩ Delete latest scan", elem_id="clear")
        note = gr.Textbox(label="Note for latest scan", placeholder="Example: itchy since last week", max_length=200)
        with gr.Row(equal_height=True):
            keep = gr.Button("📝 Save note", elem_id="report")
            clear_note = gr.Button("✖ Clear", elem_id="clear")
        summary = gr.DownloadButton("🧾 Summary for my doctor", visible=False, elem_id="report")
        download = gr.DownloadButton("⬇ Download Report (CSV)", visible=False, elem_id="report")
        clear = gr.Button("🗑 Clear History", elem_id="clear")
    with gr.Column(visible=False) as page_about:
        gr.HTML(about_html)
        topic = gr.Dropdown(class_names, value=None, label="Learn about a condition")
        topic_out = gr.Markdown()
        with gr.Accordion("📝 Questions to ask your doctor", open=False):
            gr.Markdown("- Does this spot need a biopsy?\n- How often should I have it checked?\n- What changes should I watch for?")
        with gr.Accordion("❓ Common questions", open=False):
            gr.Markdown("**Is this a diagnosis?** No. Only a doctor can diagnose.\n\n**What does confidence mean?** How strongly the model leans to one class, not a guarantee.\n\n**Is my history saved?** It is cleared when you refresh the page.")
        with gr.Accordion("📸 Tips for a clear photo", open=False):
            gr.Markdown("- Use daylight, without flash glare.\n- Keep the spot in the centre and in focus.\n- Move close, and remove hair or make-up covering it.")
        with gr.Accordion("🔍 ABCDE mole self-check", open=False):
            gr.Markdown("- **A**symmetry: the two halves do not match.\n- **B**order: uneven or blurred edge.\n- **C**olour: more than one colour.\n- **D**iameter: larger than 6 mm.\n- **E**volving: it is changing.\n\nAny of these? See a dermatologist.")

    nav = gr.Radio(choices=PAGES, value=PAGES[0], show_label=False, container=False, elem_id="nav")
    nav.change(show_page, inputs=nav,
               outputs=[page_predict, page_gallery, page_dashboard, page_results, page_about])

    nav.change(None, js="() => { setTimeout(() => { const c = document.querySelector('.gradio-container'); if (c) c.scrollTop = 0; document.getElementById('topbar').scrollIntoView({block: 'start'}); }, 150); }")

    outputs = [result_box, card, share, camera, history_state, gallery_out, dashboard_out, results_out]
    browse.upload(predict_file, inputs=[browse, history_state], outputs=outputs)
    gal_btn.upload(predict_file, inputs=[gal_btn, history_state], outputs=outputs)
    cam_btn.click(lambda: gr.update(visible=True, value=None), outputs=camera)
    camera.change(predict_app, inputs=[camera, history_state], outputs=outputs)
    report.click(lambda: "Results", outputs=nav)
    banner.click(lambda: "About", outputs=nav)
    bell.click(notify, inputs=[history_state, panel_open], outputs=[panel, panel_open])
    bell.click(lambda: gr.update(visible=False), outputs=doctor_panel)
    doctor.click(doctor_toggle, inputs=panel_open, outputs=[panel, doctor_panel, panel_open])
    nav.change(lambda: (gr.update(visible=False), gr.update(visible=False), ""), outputs=[panel, doctor_panel, panel_open])

    history_state.change(make_csv, inputs=history_state, outputs=download)
    clear.click(clear_history, outputs=[history_state, gallery_out, dashboard_out, results_out, result_box])

    pick.change(filter_gallery, inputs=[history_state, pick, order], outputs=gallery_out)
    history_state.change(filter_gallery, inputs=[history_state, pick, order], outputs=gallery_out)

    symptoms.change(symptom_advice, inputs=symptoms, outputs=advice)
    tag.click(tag_latest, inputs=[history_state, place], outputs=[history_state, results_out])
    remove.click(delete_latest, inputs=history_state, outputs=[history_state, dashboard_out, results_out, result_box])
    history_state.change(compare_html, inputs=history_state, outputs=compare)

    risks_in.change(risk_check, inputs=risks_in, outputs=risks_out)
    exam.change(exam_progress, inputs=exam, outputs=exam_out)
    keep.click(save_note, inputs=[history_state, note], outputs=[history_state, results_out])
    history_state.change(make_summary, inputs=history_state, outputs=summary)
    clear_note.click(lambda: "", outputs=note)
    topic.change(lambda t: INFO_TEXT.get(t, ""), inputs=topic, outputs=topic_out)
    order.change(filter_gallery, inputs=[history_state, pick, order], outputs=gallery_out)

    demo.load(welcome, outputs=hello)

demo.launch()