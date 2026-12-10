"""Paired BERTScore, identical detected intervals for both anonymization methods."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pii.schema import Span,read_jsonl,write_json,write_jsonl,tokenize
from pii.anonymizer import AnonymizationSession,mask
from pii.rules import digits,valid_card,valid_inn,valid_ogrnip


def chunks(text,audit,max_tokens=90):
    tokens=tokenize(text)
    start=0;out=[];i=0
    while i<len(tokens):
        j=min(i+max_tokens,len(tokens));end=tokens[j][1] if j<len(tokens) else len(text)
        crossing=[r for r in audit if r["start"]<end<r["end"]]
        if crossing:
            end=crossing[0]["start"]
            if end<=start:end=crossing[0]["end"]
        local=[r for r in audit if start<=r["start"] and r["end"]<=end]
        ref=text[start:end];syn=ref;masked=ref
        for r in reversed(local):
            a=r["start"]-start;b=r["end"]-start
            syn=syn[:a]+r["replacement"]+syn[b:]
            masked=masked[:a]+"*"*(b-a)+masked[b:]
        out.append((ref,syn,masked,max(1,len(tokenize(ref)))))
        start=end
        while i<len(tokens) and tokens[i][1]<end:i+=1
    if start<len(text):
        tail=text[start:]
        if out:
            r,s,m,w=out[-1];out[-1]=(r+tail,s+tail,m+tail,w)
        else:out=[(tail,tail,tail,1)]
    assert "".join(x[0] for x in out)==text
    return out


def main():
    import numpy as np
    import torch
    from bert_score import BERTScorer
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parents[1]
    rows=read_jsonl(root/"data/test.jsonl");pred=read_jsonl(root/"results/predictions.jsonl")
    pred_map={x["id"]:x["entities"] for x in pred}
    outputs=[];segments=[];audit_counts=Counter();failures=[]
    for row_index,row in enumerate(rows):
        session=AnonymizationSession(12012+row_index)
        spans=[Span(*s) for s in pred_map[row["id"]]]
        syn,audit=session.anonymize(row["text"],spans)
        masked=mask(row["text"],spans)
        ch=chunks(row["text"],audit)
        assert "".join(x[1] for x in ch)==syn
        assert "".join(x[2] for x in ch)==masked
        for ref,cand,mas,w in ch:segments.append({"id":row["id"],"reference":ref,"synonymic":cand,"masked":mas,"weight":w})
        outputs.append({"id":row["id"],"source":row["source"],"original":row["text"],"anonymized_text":syn,"masked_text":masked,"entities":pred_map[row["id"]],"replacements":audit})
        audit_counts.update(r["label"] for r in audit)
    write_jsonl(root/"results/anonymized_test.jsonl",outputs)
    # Audit generators on independently annotated structured gold spans too.
    properties=Counter()
    for row in rows:
        s=AnonymizationSession(12012)
        for label,a,b in row["entities"]:
            if label in ("NAME","SURNAME"):continue
            value=row["text"][a:b];changed=s.structured(value,label)
            old,new=digits(value),digits(changed)
            assert value!=changed
            if label=="INN":assert valid_inn(changed) and old[:4]==new[:4] and old[-2:]==new[-2:]
            if label=="BANK_CARD":assert valid_card(changed) and old[:6]==new[:6] and old[-4:]==new[-4:]
            if label=="OGRNIP":assert valid_ogrnip(new) and old[:5]==new[:5] and old[-1]==new[-1]
            if label=="PASSPORT":assert old[:4]==new[:4]
            if label=="EMAIL":assert value.split("@")[1]==changed.split("@")[1]
            if label=="BIRTH_CERT":assert value[:-6]==changed[:-6]
            if label=="KLADR":assert old[:5]==new[:5]
            properties[label]+=1
    write_json(root/"results/anonymization_audit.json",{"seed_for_reproducible_experiment":12012,"default_rng":"SystemRandom; fresh session for each independent call", "changed_detected_entities":dict(audit_counts),"structured_gold_checks":dict(properties),"gold_checks_total":sum(properties.values()),"failures":failures,"segments":len(segments),"session_scope":"one document; seed 12012 + document index; mappings shared across a document"})
    base="DeepPavlov/rubert-base-cased"
    scorer=BERTScorer(model_type=base,num_layers=12,lang="ru",idf=False,rescale_with_baseline=False,device="cuda" if torch.cuda.is_available() else "cpu",batch_size=8,use_fast_tokenizer=True)
    # This checkpoint omits a tokenizer length limit; bert-score forwards that
    # sentinel to the Rust tokenizer. BERT architecture itself is limited to 512.
    scorer._tokenizer.model_max_length=512
    # Avoid silently truncating anything. Both source and candidates must fit.
    lengths=[len(scorer._tokenizer.encode(s[k])) for s in segments for k in ("reference","synonymic","masked")]
    assert max(lengths)<=512,max(lengths)
    refs=[s["reference"] for s in segments]
    scores={}
    for method in ("synonymic","masked"):
        print(f"Scoring {method}: {len(segments)} segments",flush=True)
        p,r,f=scorer.score([s[method] for s in segments],refs,batch_size=8,verbose=False)
        by_doc={}
        for seg,pv,rv,fv in zip(segments,p.tolist(),r.tolist(),f.tolist()):
            a=by_doc.setdefault(seg["id"],[0.,0.,0.,0.]);w=seg["weight"]
            a[0]+=w*pv;a[1]+=w*rv;a[2]+=w*fv;a[3]+=w
        scores[method]={k:{"precision":v[0]/v[3],"recall":v[1]/v[3],"f1":v[2]/v[3]} for k,v in by_doc.items()}
    result={"model":base,"num_layers":12,"idf":False,"rescale_with_baseline":False,"hash":scorer.hash,"documents":len(rows),"segments":len(segments),"max_model_tokens":max(lengths),"chunking":"90 source evaluation tokens; entity intervals not split; no truncation", "aggregation":"source-token-weighted mean of segment scores per document; unweighted mean over documents", "same_detected_spans_for_both_methods":True,"seed":12012,"methods":{}}
    for method in scores:
        result["methods"][method]={m:float(np.mean([scores[method][r["id"]][m] for r in rows])) for m in ("precision","recall","f1")}
    diffs=np.array([scores["synonymic"][r["id"]]["f1"]-scores["masked"][r["id"]]["f1"] for r in rows])
    rng=np.random.default_rng(12012);boots=np.mean(rng.choice(diffs,size=(2000,len(diffs)),replace=True),axis=1)
    result["paired_f1_difference"]={"mean":float(diffs.mean()),"bootstrap_95_ci":[float(x) for x in np.quantile(boots,[.025,.975])],"synonymic_higher_documents":int((diffs>1e-6).sum()),"equal_documents":int((abs(diffs)<=1e-6).sum()),"numerical_equality_tolerance":1e-6}
    result["subsets"]={}
    for source in ("factRuEval2016","synthetic","negative"):
        selected=[r for r in rows if r["source"]==source]
        result["subsets"][source]={method:float(np.mean([scores[method][r["id"]]["f1"] for r in selected])) for method in scores}
    changed_ids=[o["id"] for o in outputs if o["replacements"]]
    result["changed_documents"]={"count":len(changed_ids),**{method:float(np.mean([scores[method][i]["f1"] for i in changed_ids])) for method in scores}}
    write_json(root/"results/bertscore.json",result)
    write_jsonl(root/"results/bertscore_per_document.jsonl",[{"id":r["id"],"source":r["source"],**{method:scores[method][r["id"]] for method in scores}} for r in rows])
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
