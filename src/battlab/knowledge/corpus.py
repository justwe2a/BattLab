"""Archive classification and page-preserving, paragraph-aware chunks."""
import csv
import hashlib
import json
import re
import uuid
import shutil
import subprocess
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from .config import ROOT, INDEX_ROOT, INDEX_VERSION, MODEL_ROOT

# Generic algorithms have their own retrieval scope, separate from battery physics.
METHOD_REFERENCES = {'lundberg2017shap', 'nie2023patchtst', 'ansari2024chronos',
                     'angelopoulos2022conformal', 'sklearn_pitfalls', 'phmforge2026'}
L1_ADDITIONS = {'batteryml_readme', 'batteryml_matr_baseline', 'batterylife_readme',
                'he2022dynvae_v1'}
FLOW_CORRECTIONS = {'severson2019','edge2021degradation','tran2020faultalgo'}

def compact(text):
    return re.sub(r'\s+', ' ', text).strip()

@lru_cache(maxsize=16)
def xml_sections(doc_id):
    record=next(r for r in documents() if r['id']==doc_id)
    path=ROOT/record.get('path','')
    if path.suffix!='.xml':return []
    blocks=[]
    def walk(node,parents):
        title=node.find('title')
        if node.tag=='sec' and title is not None:
            parents=[*parents,compact(' '.join(title.itertext()))]
        elif node.tag=='abstract':parents=['Abstract']
        if node.tag in ('p','mixed-citation','element-citation') and parents:
            blocks.append((' > '.join(parents),re.sub(r'\s+','',''.join(node.itertext()))))
        for child in node:walk(child,parents)
    walk(ET.parse(path).getroot(),[])
    return blocks

def source_section(doc_id,text,fallback):
    """Locate existing chunks using literal XML paragraph anchors, never inferred titles."""
    body=re.sub(r'\s+','',text);matches=[]
    for title,paragraph in xml_sections(doc_id):
        anchors=[paragraph[i:i+100] for i in range(0,max(1,len(paragraph)-99),50)]
        if any(len(anchor)>=80 and anchor in body for anchor in anchors):matches.append(title)
    return ' ; '.join(dict.fromkeys(matches)) or fallback

def documents():
    records = json.loads((ROOT/'kb/catalog.json').read_text(encoding='utf-8'))['records']
    records.append(dict(id='local_matr_protocol',title='BattLab MATR baseline: audited physical cycles and official protocol',
                        layer='L1',collection='battery',status='available',tags='LFP;MATR;RUL;dataset',
                        text_path='docs/protocols/MATR_BASELINE.md',kind='markdown',
                        source_url='docs/protocols/MATR_BASELINE.md'))
    result = []
    for record in records:
        r = dict(record)
        reference = r.get('layer') == 'REF' or r.get('collection') == 'engineering'
        method = r['id'] in METHOD_REFERENCES
        r['domain'] = 'engineering_ref' if reference else 'methodology' if method else 'battery'
        r['layer'] = 'REF' if reference else 'L2_method' if method else r.get('layer') or ('L1' if r['id'] in L1_ADDITIONS else 'L2')
        r['classification_reason'] = 'original REF/engineering' if reference else 'general algorithm or reliability method' if method else 'battery-specific protocol or study'
        tags = r.get('tags', '').upper()
        r['chemistry'] = [name for name in ('LFP','NCM','NCA','LTO') if name in tags or (name == 'NCM' and 'NMC' in tags)] or ['general']
        keywords = (r.get('tags','')+' '+r['title']).lower()
        r['task_type'] = [task for task, words in {
            'life_prediction': ['rul','lifetime','cycle life','life prediction'],
            'health_estimation': ['soh','health','capacity estimation'],
            'fault_diagnosis': ['fault','diagnos','anomaly','thermal runaway'],
            'degradation': ['degradation','mechanism','aging','plating'],
            'dataset_protocol': ['dataset','benchmark','batteryml','batterylife'],
        }.items() if any(word in keywords for word in words)] or ['general']
        result.append(r)
    return result

def pages(record):
    text = (ROOT/record['text_path']).read_text(encoding='utf-8')
    matches = list(re.finditer(r'\[PDF page (\d+)\]', text))
    if matches:
        # M0's -layout output interleaves two columns in these reviewed papers.
        # Keep originals; derive reading-order text and verify physical page count.
        if record['id'] in FLOW_CORRECTIONS:
            corrected = INDEX_ROOT/(record['id']+'.reading_order.txt')
            if not corrected.exists():
                command = shutil.which('pdftotext')
                if not command:
                    raise RuntimeError('pdftotext required for documented two-column correction')
                result = subprocess.run([command,'-enc','UTF-8',str(ROOT/record['path']),'-'],capture_output=True,check=True)
                corrected.write_bytes(result.stdout)
            flow = corrected.read_text(encoding='utf-8').split('\f')
            if not flow[-1].strip(): flow.pop()
            if len(flow)!=len(matches): raise ValueError('PDF physical page count differs from M0 extraction')
            for match, body in zip(matches,flow):
                yield int(match.group(1)),body
            return
        for i, match in enumerate(matches):
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            yield int(match.group(1)), text[match.end():end]
    else:
        yield None, text

def page_text(doc_id, page):
    record = next(r for r in documents() if r['id'] == doc_id)
    return next(text for number, text in pages(record) if number == page)

def chunk_page(text, target=2400, overlap=300):
    # Preserve paragraph/table blocks when practical; long blocks split on sentences.
    paragraphs = [compact(p) for p in re.split(r'\n\s*\n', text) if compact(p)]
    units = []
    for paragraph in paragraphs:
        if len(paragraph) <= target * 1.5:
            units.append(paragraph)
        else:
            units.extend(re.split(r'(?<=[.!?。！？])\s+', paragraph))
    current = ''
    for unit in units:
        # Pathological extraction lines have no punctuation: retain bounded overlap.
        pieces = [unit[i:i+target] for i in range(0, len(unit), target)] if len(unit)>target*2 else [unit]
        for piece in pieces:
            if current and len(current)+len(piece)>target:
                yield current
                tail = current[-overlap:]
                current = tail[tail.find(' ')+1:] if ' ' in tail else tail
            current = (current+'\n'+piece).strip()
    if current:
        yield current

def token_chunks(text, title, tokenizer):
    """Bound the real tokenizer length; reserve room for title and reranker query."""
    budget=640-len(tokenizer.encode(title,add_special_tokens=False).ids)-8
    while text:
        encoded=tokenizer.encode(text,add_special_tokens=False)
        if len(encoded.ids)<=budget:
            yield text
            break
        end=encoded.offsets[budget-1][1]
        natural=max(text.rfind('\n',0,end),text.rfind('. ',0,end),text.rfind('。',0,end))
        cut=natural+1 if natural>end*.7 else end
        yield text[:cut].strip()
        used=sum(stop<=cut for _,stop in encoded.offsets)
        restart=encoded.offsets[max(1,used-64)][0]
        text=text[restart:].strip()

def build_corpus(store):
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(MODEL_ROOT/'bge-m3/tokenizer.json'))
    with store.connect() as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS kb_documents(doc_id TEXT PRIMARY KEY,layer TEXT,domain TEXT,status TEXT,metadata TEXT);
        CREATE TABLE IF NOT EXISTS kb_terms(term_id INTEGER PRIMARY KEY,zh TEXT,en TEXT,abbr TEXT,category TEXT,synonyms TEXT,note TEXT);
        CREATE TABLE IF NOT EXISTS kb_mechanisms(mechanism_id TEXT PRIMARY KEY,feature TEXT,direction TEXT,chemistry TEXT,status TEXT,content TEXT);
        ''')
        for r in documents():
            c.execute('INSERT OR REPLACE INTO kb_documents VALUES(?,?,?,?,?)',
                      (r['id'],r['layer'],r['domain'],r['status'],json.dumps(r,ensure_ascii=False)))
        with (ROOT/'terms.csv').open(encoding='utf-8-sig',newline='') as f:
            terms = list(csv.DictReader(f))
        for i,t in enumerate(terms):
            c.execute('INSERT OR REPLACE INTO kb_terms VALUES(?,?,?,?,?,?,?)',
                      (i,t['zh'],t['en'],t['abbr'],t['category'],t['synonyms'],t['note']))
    chunks = []
    for r in documents():
        if r['domain'] not in ('battery','methodology') or r['status'] != 'available':
            continue
        for number, text in pages(r):
            # Section is a source locator, never an invented PDF page for HTML/XML.
            section = f'PDF page {number}' if number is not None else 'full text (unpaginated)'
            bodies=(bounded for paragraph in chunk_page(text) for bounded in token_chunks(paragraph,r['title'],tokenizer))
            for ordinal, body in enumerate(bodies):
                digest = hashlib.sha256(body.encode()).hexdigest()
                key = f'{INDEX_VERSION}/{r["id"]}/{number}/{ordinal}'
                chunks.append(dict(id=str(uuid.uuid5(uuid.NAMESPACE_URL,key)),text=body,
                    doc_id=r['id'],title=r['title'],domain=r['domain'],layer=r['layer'],
                    page_start=number,page_end=number,section=source_section(r['id'],body,section),chemistry=r['chemistry'],
                    task_type=r['task_type'],source_url=r.get('source_url') or r.get('resolved_url') or r.get('requested_url') or r.get('landing_url'),
                    text_hash=digest,index_version=INDEX_VERSION,review_status='source_extracted'))
    path = INDEX_ROOT/'chunks.jsonl'
    path.write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in chunks),encoding='utf-8')
    (INDEX_ROOT/'document_classification.json').write_text(json.dumps(documents(),ensure_ascii=False,indent=2),encoding='utf-8')
    return chunks
