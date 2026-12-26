"""Watching a loop loop.

    python -m lamplight.play FILE [FILE ...] [--no-open]

For each film (.mp4, .webm, .mov) or animation (.gif, .webp), writes FILE.loop.html beside it: a
black page that plays it on repeat, scaled to fill the window, with no controls in the way. Then it opens
the first page in the default browser, so a loop can be watched as a loop on any machine that has a
browser, with nothing to install.

On the page: click or Space pauses and plays a film (an animated image can't be paused), F toggles full screen, and the cursor hides itself
when you stop moving it. The page refers to the file by name, so keep the two together.

An MP4 can't carry "play me forever" inside it; that's the player's to decide, which is why this
exists. GIF and WebP loop by themselves, and get a page anyway so they're watched the same way.
How cleanly the wrap plays is up to the browser. Pseudo watched the moths and the Ramos tree on
Ubuntu on 2026-12-26 and found the loop smooth in both Firefox and Chrome, and full screen scales
more cleanly than a GIF does.
"""
import argparse
import html
import os
import urllib.parse
import webbrowser

VIDEO = {'.mp4', '.webm', '.mov', '.m4v'}
IMAGE = {'.gif', '.webp', '.png', '.apng'}

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #000; overflow: hidden; }}
  body {{ display: flex; align-items: center; justify-content: center; cursor: default; }}
  body.idle {{ cursor: none; }}
  #m {{ width: 100vw; height: 100vh; object-fit: contain; }}
  #hint {{ position: fixed; bottom: 14px; left: 0; right: 0; text-align: center;
          font: 13px/1.4 system-ui, sans-serif; color: #888; transition: opacity 1.5s; }}
  body.idle #hint {{ opacity: 0; }}
</style>
</head>
<body>
{media}
<div id="hint">{title} &middot; {hint}</div>
<script>
  const m = document.getElementById('m');
  const isVideo = m.tagName === 'VIDEO';
  function toggle() {{
    if (!isVideo) return;
    if (m.paused) m.play(); else m.pause();
  }}
  function full() {{
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  }}
  document.addEventListener('click', toggle);
  document.addEventListener('keydown', e => {{
    if (e.code === 'Space') {{ e.preventDefault(); toggle(); }}
    else if (e.key === 'f' || e.key === 'F') full();
  }});
  let t;
  function wake() {{
    document.body.classList.remove('idle');
    clearTimeout(t);
    t = setTimeout(() => document.body.classList.add('idle'), 2500);
  }}
  document.addEventListener('mousemove', wake);
  wake();
</script>
</body>
</html>
"""


def page_for(path):
    """Write PATH.loop.html beside PATH and return the page's path."""
    path = os.path.abspath(path)
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    src = html.escape(urllib.parse.quote(name), quote=True)
    if ext in VIDEO:
        media = f'<video id="m" src="{src}" autoplay loop muted playsinline></video>'
        hint = 'click or space to pause &middot; F for full screen'
    elif ext in IMAGE:
        media = f'<img id="m" src="{src}" alt="{html.escape(name, quote=True)}">'
        hint = 'F for full screen'  # an animated image can't be paused from a page
    else:
        raise SystemExit(f'{name}: not a film or an animation lamplight.play knows ({ext or "no extension"})')
    out = path + '.loop.html'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(PAGE.format(title=html.escape(name), media=media, hint=hint))
    return out


def main():
    ap = argparse.ArgumentParser(description='Write a looping player page beside each file and open the first.')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--no-open', action='store_true', help="write the pages but don't open a browser")
    a = ap.parse_args()
    pages = [page_for(p) for p in a.files]
    for p in pages:
        print(p)
    if not a.no_open:
        webbrowser.open('file://' + urllib.parse.quote(pages[0]))


if __name__ == '__main__':
    main()
