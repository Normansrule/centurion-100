"""Build docs/learn.html (the website's "Learn" page) from GUIDE.md.

Usage: pip install markdown && python scripts/make_learn.py
"""
import os
import re

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "GUIDE.md"), encoding="utf-8").read()
src = src.replace("<!-- centurion-x-numbers -->", "")
md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
body = md.convert(src)
# The guide's own contents list is replaced by the sticky sidebar.
body = re.sub(r"<p><strong>Contents</strong></p>\s*<ol>.*?</ol>", "", body, count=1, flags=re.S)
# Links into the repo should work from the website too.
body = re.sub(r'href="(centurion|docs|tests|scripts)/', r'href="https://github.com/Normansrule/centurion-100/blob/main/\1/', body)
toc = "".join(f'<a href="#{t["id"]}">{t["name"]}</a>' for t in md.toc_tokens[0]["children"]) if md.toc_tokens else ""

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>How Centurion works · a guided tour with worked examples</title>
<meta name="description" content="Every mechanism of the Centurion-100 transformer explained with real numbers from the trained tiny model.">
<link rel="icon" href="assets/logo.svg">
<link rel="stylesheet" href="assets/style.css">
</head>
<body class="learn">
<nav class="top">
  <a class="brand" href="index.html"><img src="assets/logo.svg" alt="" width="26" height="26"> Centurion-100</a>
  <div class="links"><a href="index.html#lab">Live lab</a><a href="3d.html">3D</a><a href="index.html">Explorer</a><a href="https://github.com/Normansrule/centurion-100">GitHub</a></div>
</nav>
<div class="learn-wrap">
  <aside class="learn-toc"><b>Contents</b>{toc}<a class="btn primary" href="index.html#lab">▶ Try it in the Live lab</a></aside>
  <article class="learn-body">
{body}
  </article>
</div>
<script>
// Highlight the section being read in the sidebar.
(function () {{
  var links = Array.prototype.slice.call(document.querySelectorAll('.learn-toc a[href^="#"]'));
  var heads = links.map(function (a) {{ return document.getElementById(a.getAttribute('href').slice(1)); }});
  function on() {{
    var y = window.scrollY + 120, k = 0;
    heads.forEach(function (h, i) {{ if (h && h.offsetTop <= y) k = i; }});
    links.forEach(function (a, i) {{ a.classList.toggle('on', i === k); }});
  }}
  window.addEventListener('scroll', on, {{ passive: true }}); on();
}})();
</script>
</body>
</html>
"""
open(os.path.join(ROOT, "docs", "learn.html"), "w", encoding="utf-8").write(page)
print("wrote docs/learn.html")
