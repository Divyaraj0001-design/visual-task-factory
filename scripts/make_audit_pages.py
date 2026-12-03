"""Split results/human_audit.csv into 4 self-contained HTML pages (one per annotator).

    python3 scripts/make_audit_pages.py          # -> results/audit/part1..4.html
Pages are fully self-contained (images embedded): just send part1..4.html to each person.
Each annotator opens their page in a browser, answers from the chart only, clicks "Download CSV".
Then put the 4 downloaded CSVs in results/audit/ and run:
    python3 scripts/merge_audit.py               # -> results/human_audit_filled.csv
    .venv/bin/python -m verify.audit_agreement results/human_audit_filled.csv
Reference answers are NOT in these pages.
"""
import base64, csv, html, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "results/human_audit.csv", newline="", encoding="utf-8")))
out = ROOT / "results/audit"; out.mkdir(exist_ok=True)
N = 4
HINT = {"category": "type the crop name, e.g. Rice", "integer": "type a whole number, e.g. 3",
        "number": "type a number (Rs/kg), e.g. 12"}
PAGE = """<!doctype html><meta charset=utf-8><title>Audit part {p}</title>
<style>body{{font-family:system-ui;max-width:900px;margin:24px auto;padding:0 12px}}
.t{{border:1px solid #ccc;border-radius:8px;padding:12px;margin:14px 0}}img{{max-width:100%}}
input.a{{font-size:18px;padding:6px;width:260px}}.h{{color:#666;font-size:13px}}
button{{font-size:16px;padding:10px 18px}}</style>
<h2>Audit part {p} of {n} ({c} tasks)</h2>
<p>Look ONLY at the chart. Answer each question as precisely as you can. Do not ask a model.
Skip nothing; if unsure, give your best guess and add a note.</p>
<p>Your name: <input id=who size=20> <button onclick=dl()>Download CSV</button> <span id=cnt></span></p>
{items}
<script>
const rows={data};
function dl(){{
 const who=document.getElementById('who').value.trim();
 if(!who){{alert('Enter your name first');return;}}
 let out=[['id','image','question','answer_type','human_answer','annotator','notes']];
 rows.forEach((r,i)=>out.push([r.id,r.image,r.question,r.answer_type,
   document.getElementById('a'+i).value.trim(),who,document.getElementById('n'+i).value.trim()]));
 const csv=out.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{{type:'text/csv'}}));
 a.download='audit_part{p}_'+who.replace(/\\s+/g,'_')+'.csv';a.click();}}
document.addEventListener('input',()=>{{let d=rows.filter((_,i)=>document.getElementById('a'+i).value.trim()).length;
 document.getElementById('cnt').textContent=d+'/'+rows.length+' answered';}});
</script>"""
size = -(-len(rows) // N)
for p in range(N):
    chunk = rows[p * size:(p + 1) * size]
    items = ""
    for i, r in enumerate(chunk):
        items += (f'<div class=t><b>{i+1}.</b> {html.escape(r["question"])}<br>'
                  f'<img src="data:image/png;base64,{base64.b64encode((ROOT / r["image"]).read_bytes()).decode()}"><br>'
                  f'<input class=a id=a{i} placeholder="answer"> <span class=h>{HINT.get(r["answer_type"],"")}</span> '
                  f'<input id=n{i} placeholder="notes (optional)" size=30></div>')
    data = json.dumps([{k: r[k] for k in ("id", "image", "question", "answer_type")} for r in chunk])
    (out / f"part{p+1}.html").write_text(PAGE.format(p=p+1, n=N, c=len(chunk), items=items, data=data), encoding="utf-8")
    print(f"part{p+1}.html  {len(chunk)} tasks")
