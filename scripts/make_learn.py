"""Build docs/learn.html (the website's "Learn" page) from GUIDE.md.

Usage: pip install markdown && python scripts/make_learn.py
"""
import os
import re

import markdown


QUIZ = [
    ("Why can you read a sensible guess after <i>any</i> layer?",
     ["Every layer has its own output head", "Layers add to the residual stream and never overwrite it", "The model is trained 100 times, once per depth"], 1,
     "Each layer adds its contribution to a running summary, so the summary is always usable; the logit lens just applies the final head early."),
    ("On “12 + 7 = ”, TAP-1 gave “1” 57% probability but only 18% confidence. What does that tell you?",
     ["The confidence head is broken", "The tap has learned its arithmetic guesses are often wrong", "TAP-1 is switched off"], 1,
     "Confidence is trained on “was this tap right?”, so it learns where the tap is unreliable, separately from how peaked its guess is."),
    ("A DeltaNet memory gets key k with value 5, then the same key with value 2. What does reading k return?",
     ["7, the sum", "2, the newest value", "5, the first value"], 1,
     "The delta rule subtracts what the key used to map to before writing, so the memory is corrected rather than piled up."),
    ("Centurion's MoE balancing bias changes…",
     ["which experts are picked, not how much they contribute", "how much each expert contributes", "the expert weights themselves"], 0,
     "The bias is added only for the top-k choice; the mixing weights use the unbiased sigmoid scores."),
    ("The correction gates started at 0.018 and ended near 0.05. What happened?",
     ["Training failed to move them", "The model learned that the tap drafts are useful and opened the gate", "They were clipped"], 1,
     "A small starting gate means the draft path cannot disrupt early training; the model opens it only as far as it helps."),
    ("With self-speculative decoding, how does the output compare to running the full model on every token?",
     ["Identical", "Slightly worse", "Better"], 0,
     "Drafts are only kept when the full model agrees, and the full model's own token is added at the first disagreement."),
    ("At 262,144 tokens of context, which layers need most of the KV-cache memory?",
     ["Sliding-window layers", "Global layers", "DeltaNet layers"], 1,
     "Global layers keep every token (10.74 GB of 11.26 GB); sliding ones keep 4,096 and DeltaNet keeps a fixed matrix."),
    ("How many parameters does Centurion-100 use for each token?",
     ["567.75 billion", "53.69 billion", "7,168"], 1,
     "Only the shared expert and 8 of 128 routed experts run per layer, plus attention and the rest: 53.69B of 567.75B."),
    ("Why does writing the answer to 38 + 47 as <code>8+7=5 c1, 3+4+1=8 = 85</code> help a tiny model so much?",
     ["It makes the model bigger", "Each character then depends only on a single-digit fact and characters already written", "The model has seen these exact sums before"], 1,
     "Written left to right, the plain answer's first digit depends on a carry the model hasn't computed yet. Showing the work turns one hard jump into a chain of easy lookups (GUIDE §16)."),
]


def quiz_html():
    out = ['<section class="quiz" id="quiz"><h2>Check yourself</h2><p>' + f'{len(QUIZ)} quick questions. Click an answer to see why.</p>']
    for i, (q, opts, ok, why) in enumerate(QUIZ):
        out.append(f'<div class="q" data-ok="{ok}"><p><b>{i + 1}.</b> {q}</p><div class="opts">')
        out += [f'<button data-i="{j}">{o}</button>' for j, o in enumerate(opts)]
        out.append(f'</div><p class="why">{why}</p></div>')
    out.append('<p class="score" id="quizScore"></p></section>')
    return "".join(out)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "GUIDE.md"), encoding="utf-8").read()
src = src.replace("<!-- centurion-x-numbers -->", "")
md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
body = md.convert(src)
# The guide's own contents list is replaced by the sticky sidebar.
body = re.sub(r"<p><strong>Contents</strong></p>\s*<ol>.*?</ol>", "", body, count=1, flags=re.S)
# Links into the repo should work from the website too.
body = re.sub(r'href="(centurion|docs|tests|scripts)/', r'href="https://github.com/Normansrule/centurion-100/blob/main/\1/', body)
toc_extra = '<a href="#quiz">Check yourself</a>'
toc = "".join(f'<a href="#{t["id"]}">{t["name"]}</a>' for t in md.toc_tokens[0]["children"]) if md.toc_tokens else ""

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>How Centurion works · a guided tour with worked examples</title>
<meta name="description" content="Every mechanism of the Centurion-100 transformer explained with real numbers from the trained tiny model.">
<link rel="icon" href="assets/logo.svg">
<link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" content="#07080d">
<link rel="apple-touch-icon" href="assets/icon-192.png">
<link rel="stylesheet" href="assets/style.css">
</head>
<body class="learn">
<nav class="top">
  <a class="brand" href="index.html"><img src="assets/logo.svg" alt="" width="26" height="26"> Centurion-100</a>
  <div class="links"><a href="index.html#lab">Live lab</a><a href="3d.html">3D</a><a href="index.html">Explorer</a><a href="https://github.com/Normansrule/centurion-100">GitHub</a></div>
</nav>
<div class="learn-wrap">
  <aside class="learn-toc"><b>Contents</b>{toc}{toc_extra}<a class="btn primary" href="index.html#lab">▶ Try it in the Live lab</a></aside>
  <article class="learn-body">
{body}
{quiz_html()}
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
  // quiz
  var right = 0, done = 0;
  document.querySelectorAll('.quiz .q').forEach(function (q) {{
    q.querySelectorAll('button').forEach(function (b) {{ b.onclick = function () {{
      if (q.classList.contains('answered')) return;
      q.classList.add('answered'); done++;
      var ok = b.dataset.i === q.dataset.ok; if (ok) right++;
      b.classList.add(ok ? 'right' : 'wrong'); q.querySelector('[data-i="' + q.dataset.ok + '"]').classList.add('right');
      document.getElementById('quizScore').textContent = right + ' of ' + done + ' right' + (done === document.querySelectorAll('.quiz .q').length ? (right >= done - 1 ? ' · you could teach this!' : ' · reread the sections you missed') : '');
    }}; }});
  }});
}})();
</script>
<script src="assets/pwa.js"></script>
</body>
</html>
"""
open(os.path.join(ROOT, "docs", "learn.html"), "w", encoding="utf-8").write(page)
print("wrote docs/learn.html")
