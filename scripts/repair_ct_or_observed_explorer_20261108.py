"""Correct derived explorer labels; preserve all prompts, responses and archives."""
import hashlib
import json
import re
import zipfile
from scripts import ct_or_remaining_search_20261108 as s

d=s.data


def main():
    full=s.ASSETS/'complete_release';path=full/'examples.html'
    before=d.sha(full/'en/core.json')
    page=path.read_text(encoding='utf-8')
    intro=('<h1>CT-OR Frontier-Observed v1.1</h1>'
        '<p>기존 175상황 중 지정 함정답이 1회 이상 관찰된 138상황·12유형입니다. '
        '대조·함정 137쌍과 대조 미확정 상황의 함정 1개를 합쳐 총 275입력입니다. '
        '추가 표현과 반복 관찰은 독립 상황 수로 세지 않습니다.</p>'
        '<p>대응 대조군 정답 확인: 108상황. 원대조군 정답 확인: 29상황. 대조군 정답 미확정: 1상황. '
        '대조 정답이 필요한 분석에는 correct_control_confirmed=true인 137상황만 사용합니다. '
        '1회 관찰은 반복 안정성이나 문장 구조의 인과적 증명을 뜻하지 않습니다. '
        '오류·잘림·미판정은 함정답 관찰로 세지 않습니다.</p>')
    page,n=re.subn(r'<h1>.*?</h1><p>.*?</p><p>.*?</p>',lambda _:intro,page,count=1,flags=re.S)
    assert n==1
    page=re.sub(r'<title>.*?</title>','<title>CT-OR Frontier-Observed v1.1</title>',page,count=1)
    path.write_text(page,encoding='utf-8')
    assert d.sha(full/'en/core.json')==before
    manifest={p.relative_to(full).as_posix():{'sha256':d.sha(p),'bytes':p.stat().st_size} for p in full.rglob('*') if p.is_file() and p.name!='manifest.json'}
    d.dump(full/'manifest.json',manifest)
    archive=d.ROOT/'results/CT_OR_Frontier_Observed_v1_1_final_20261108.zip'
    assert not archive.exists()
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in full.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(full).as_posix())
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(archive) as z:
        for name,r in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    ptrpath=d.ROOT/'experiments/datasets/ct_or_frontier_observed_current.json'
    ptr=d.read(ptrpath);ptr['manifest_sha256']=d.sha(full/'manifest.json');d.dump(ptrpath,ptr)
    receipt=d.read(s.OUT/'current_delivery_manifest.json')
    receipt.update(full_dataset_zip=str(archive),sha256=d.sha(archive),
        presentation_correction='Explorer version and introduction corrected in UTF-8. No questions, responses, or data records changed.',
        dataset_records_sha256_unchanged=before)
    d.dump(s.OUT/'current_delivery_manifest.json',receipt)
    print(json.dumps({'archive':str(archive),'sha256':d.sha(archive),'data_sha256_unchanged':before}))


if __name__=='__main__':main()
