from pathlib import Path
import hashlib,json,urllib.request
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';url='https://huggingface.co/spaces/Qwen/QwenScope/raw/8f9f60b7eb3e19207bfd640214c9ae68320e6453/app.py'
p=O/'official_QwenScope_app_8f9f60b7.py'
if not p.exists():
    with urllib.request.urlopen(url,timeout=60)as response:p.write_bytes(response.read())
text=p.read_text(encoding='utf-8');assert'def topk_relu'in text and'torch.relu'in text and'def compute_sae_features'in text
encoder=R/'results/ct_or_observed_sae_20261108/recovered/official_encoder.py'
receipt={'source_url':url,'source_revision':'8f9f60b7eb3e19207bfd640214c9ae68320e6453','source_local_file':p.name,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'frozen_encoder_local_source':str(encoder.relative_to(R)),'frozen_encoder_sha256':hashlib.sha256(encoder.read_bytes()).hexdigest(),'formula':'uncentered preactivation h@W_enc.T+b_enc, ReLU, positivevalueTopK; decoderbiasnotsubtractedfrominput','official_reference':'QwenScope app topk_relu and compute_sae_features. READMEcompactsnippetwithoutReLUdiffersifanyrowhasfewerthanKpositivepreactivations; ourreferenceisexplicitpinnedofficialAPP.','per_batch_diagnostic':'MinselectedpositivecountinTopKvalues; KmeansatleastKpositivepreactivationsandREADME/appdifferenceimmaterialonthatrow.'}
(O/'official_encoder_reference_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt))
