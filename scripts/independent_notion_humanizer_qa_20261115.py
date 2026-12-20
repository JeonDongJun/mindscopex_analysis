"""Read-only comparison of editor snapshots; writes only independent QA receipts."""
from __future__ import annotations
import collections
import difflib
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/notion_humanizer_20261115'
OUT = BASE / 'independent_qa'

def sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def protected(text: str) -> dict:
    fenced = re.findall(r'(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1\s*$', text)
    # Keep complete fenced regions, including their language and whitespace.
    fenced_full = [m.group(0) for m in re.finditer(r'(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1\s*$', text)]
    stripped = re.sub(r'(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1\s*$', '', text)
    return {
        'fenced_blocks': fenced_full,
        'inline_code': re.findall(r'`+[^`\n]*`+|<code>.*?</code>', stripped, re.S),
        'equations': re.findall(r'(?ms)^\$\$\s*\n.*?^\$\$\s*$', text),
        'urls': re.findall(r'(?:https?://|notion-file-block://|file-upload://|collection://|user://|discussion://)[^\s<>"\)]+', text),
        'native_structure': re.findall(r'</?(?:page|database|image|file|audio|video|pdf|embed|bookmark|mention|date|link-preview|synced-block|synced-block-reference)\b[^>]*>', text),
        'pipe_table_lines': [line for line in text.splitlines() if line.lstrip().startswith('|')],
        'xml_tables': re.findall(r'<table\b[^>]*>.*?</table>', text, re.S),
        'blockquotes': [line for line in text.splitlines() if line.lstrip().startswith('>')],
        'inline_math': re.findall(r'(?<![\\$])\$(?!\$)[^\n$]*(?<!\\)\$(?!\$)', stripped),
    }

def token_delta(before: str, after: str, pattern: str) -> dict:
    a,b = collections.Counter(re.findall(pattern,before)),collections.Counter(re.findall(pattern,after))
    return {'removed_occurrences':dict(a-b),'added_occurrences':dict(b-a),'removed_unique':sorted(a.keys()-b.keys()),'added_unique':sorted(b.keys()-a.keys())}

def compare(before_path: Path) -> dict:
    after_path = before_path.with_name(before_path.name.replace('before.md','after.md'))
    before,after = before_path.read_text(encoding='utf-8'),after_path.read_text(encoding='utf-8')
    a,b=protected(before),protected(after)
    checks={key:a[key]==b[key] for key in a}
    patch_path=before_path.with_name(before_path.name.replace('before.md','patches.json'))
    patch_reconstructs=None
    if patch_path.exists():
        patches=json.loads(patch_path.read_text(encoding='utf-8'))
        if isinstance(patches,dict): patches=patches.get('content_updates',patches.get('patches',[]))
        projected=before
        for patch in patches:
            old,new=patch['old_str'],patch['new_str']
            assert old in projected,(str(patch_path),old[:80])
            projected=projected.replace(old,new) if patch.get('replace_all_matches') else projected.replace(old,new,1)
        patch_reconstructs=projected==after
    failures={key:{'before_count':len(a[key]),'after_count':len(b[key]),'removed':list((collections.Counter(a[key])-collections.Counter(b[key])).elements()),'added':list((collections.Counter(b[key])-collections.Counter(a[key])).elements())} for key,ok in checks.items() if not ok}
    return {
        'before':before_path.relative_to(ROOT).as_posix(),'after':after_path.relative_to(ROOT).as_posix(),
        'before_sha256':sha(before),'after_sha256':sha(after),
        'before_characters':len(before),'after_characters':len(after),
        'before_heading_count':len(re.findall(r'(?m)^#{1,6} ',before)),
        'after_heading_count':len(re.findall(r'(?m)^#{1,6} ',after)),
        'protected_checks':checks,'protected_failures':failures,
        'digit_component_counter_unchanged':collections.Counter(re.findall(r'\d+',before))==collections.Counter(re.findall(r'\d+',after)),
        'patches_reconstruct_after':patch_reconstructs,
        'numeric_delta':token_delta(before,after,r'(?<![A-Za-z0-9_])\d+(?:[.,:/]\d+)*(?:%|B|K)?'),
        'literal_english_terms_delta':token_delta(before,after,r'\b[A-Za-z][A-Za-z0-9_.-]*\b'),
        'diff':list(difflib.unified_diff(before.splitlines(),after.splitlines(),fromfile='before',tofile='after',lineterm='',n=2)),
        'prose_semantic_review':'pending human/model reading; mechanical checks do not establish meaning preservation',
    }

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pairs=[];pending=[]
    for p in sorted(BASE.rglob('*before.md')):
        if 'independent_qa' in p.parts: continue
        after=p.with_name(p.name.replace('before.md','after.md'))
        if not after.exists():pending.append(p.relative_to(ROOT).as_posix());continue
        row=compare(p);pairs.append(row)
        name=p.parent.name+'_'+p.name.replace('before.md','comparison.json')
        (OUT/name).write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={'paired_pages':len(pairs),'pending_after_snapshots':pending,
             'all_protected_equal':all(all(p['protected_checks'].values()) for p in pairs),
             'pages':[{'before':p['before'],'heading_count':p['before_heading_count'],'checks':p['protected_checks'],'digit_component_counter_unchanged':p['digit_component_counter_unchanged'],'patches_reconstruct_after':p['patches_reconstruct_after'],'numeric_removed_unique':p['numeric_delta']['removed_unique'],'numeric_added_unique':p['numeric_delta']['added_unique']} for p in pairs]}
    (OUT/'mechanical_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2))

if __name__=='__main__': main()
