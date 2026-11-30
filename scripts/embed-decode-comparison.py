"""Embed the fixed six-curve result and page assets into the site with synchronous data assets."""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / 'glm53_prefill_decode_operator_block_diagram.html'
original = path.read_bytes().decode('utf-8')
newline = '\r\n' if '\r\n' in original else '\n'
html = original.replace('\r\n', '\n')

def asset(tag, name, body, attrs=''):
    global html
    block = f'<{tag} id="{name}"{attrs}>\n{body.strip()}\n</{tag}>'
    pattern = rf'<{tag} id="{name}"[^>]*>[\s\S]*?</{tag}>'
    if re.search(pattern, html):
        html = re.sub(pattern, lambda _: block, html, count=1)
    else:
        marker = '</head>' if tag == 'style' else '</body>'
        assert marker in html
        html = html.replace(marker, block+'\n'+marker, 1)

def external_json(name, filename, data):
    global html
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    js = "(() => {\n  const node = document.createElement('script');\n"
    js += f"  node.id = {json.dumps(name)}; node.type = 'application/json';\n"
    js += "  node.textContent = JSON.stringify(" + payload + ");\n"
    js += "  document.currentScript.before(node);\n})();\n"
    (root / filename).write_text(js, encoding='utf-8')
    block = f'<script id="{name}-loader" src="{filename}"></script>'
    pattern = rf'<script id="{name}(?:-loader)?"[^>]*>[\s\S]*?</script>'
    assert re.search(pattern, html), name
    html = re.sub(pattern, lambda _: block, html, count=1)

external_json('cache-data', 'data/glm53-cache-reference.js', json.loads((root / 'data/glm53-cache-reference.json').read_text(encoding='utf-8')))

body = (root / 'src/decode-comparison.html').read_text(encoding='utf-8').strip()
block = '<!-- decode-comparison-page:start -->\n'+body+'\n<!-- decode-comparison-page:end -->'
pattern = r'<!-- decode-comparison-page:start -->[\s\S]*?<!-- decode-comparison-page:end -->'
if re.search(pattern, html):
    html = re.sub(pattern, lambda _: block, html, count=1)
else:
    marker = '<section id="ds41-root"'
    assert html.count(marker) == 1
    html = html.replace(marker, block+'\n'+marker, 1)

# The shared model router owns the tabs and chooses the active model's panel.
# Rebuilding GLM curves only refreshes the GLM section and its data/assets.
assert 'id="comparison-tab"' in html and 'id="comparison-page"' in html

data = json.loads((root / 'data/decode-comparison-b28.json').read_text(encoding='utf-8'))
assert len(data['series']) == 6
asset('style', 'comparison-style', (root / 'src/decode-comparison.css').read_text(encoding='utf-8'))
external_json('comparison-data', 'data/decode-comparison-b28.js', data)
asset('script', 'comparison-script', (root / 'src/decode-comparison.js').read_text(encoding='utf-8'))
path.write_bytes(html.replace('\n',newline).encode('utf-8'))
print('Embedded page 5, six B28-corrected curves and synchronous data assets.')
