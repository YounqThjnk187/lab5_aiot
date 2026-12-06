"""Build portable Lab05 bundles using the exact Lab04 split and Lab03 VNTS manifest."""
import argparse, collections, csv, json, shutil, sys, zipfile
from pathlib import Path
import numpy as np
import onnx
import torch
from torchvision.datasets import GTSRB
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edge import sha, dump, read, session, predict, golden, writecsv, MODELS, DATASETS


def locate(base,marker,archive_key,extract):
    base=Path(base); marker=Path(marker)
    if not base.exists(): raise FileNotFoundError(base)
    if base.is_file(): archives=[base]; dirs=[]
    else:
        dirs=[base]+[p.parents[len(marker.parts)-1] for p in base.rglob(marker.name) if p.is_file() and p.as_posix().endswith('/'+marker.as_posix())]
        archives=[p for p in base.rglob('*.zip') if archive_key in p.name.lower()]
    for d in dirs:
        if (d/marker).is_file(): return d
    for path in archives:
        with zipfile.ZipFile(path) as z:
            hits=[n for n in z.namelist() if n==marker.as_posix() or n.endswith('/'+marker.as_posix())]
            if not hits: continue
            extract.mkdir(parents=True,exist_ok=True)
            for item in z.infolist():
                if not (extract/item.filename).resolve().is_relative_to(extract.resolve()): raise ValueError('Unsafe archive path')
            z.extractall(extract)
            d=(extract/hits[0]).parents[len(marker.parts)-1]
            if (d/marker).is_file(): return d
    raise FileNotFoundError(f'Cannot find {marker} under {base}; add artifact ZIP or extracted dataset')


def reference_preprocess(path,c):
    # Independent reference: exact numpy/PIL implementation from executed Lab04 cell 10.
    size=c['input']['shape'][-1]
    with Image.open(path) as img:
        resized=img.convert('RGB').resize((size,size),resample=Image.Resampling.BILINEAR)
        chw=np.asarray(resized,dtype=np.uint8).transpose(2,0,1)
    x=chw.astype(np.float32)[None]/255.0
    norm=c['input']['normalization']; mean=np.asarray(norm['mean'],dtype=np.float32).reshape(1,3,1,1); std=np.asarray(norm['std'],dtype=np.float32).reshape(1,3,1,1)
    return np.ascontiguousarray((x-mean)/std,dtype=np.float32)


def vnts_rows(lab3,vnts,c):
    index=collections.defaultdict(list)
    for p in vnts.rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}: index[(p.parent.name,p.name)].append(p)
    with (lab3/'report/vnts_split.csv').open(encoding='utf-8') as f: orig=list(csv.DictReader(f))
    groups={s:{r['group'] for r in orig if r['split']==s} for s in ('train','val','test')}
    if any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]): raise ValueError('VNTS group leakage')
    classes=c['output']['class_names']; rows=[]
    for r in orig:
        if r['split'] not in ('val','test'): continue
        y=int(r['label']); old=Path(r['path']); choices=index[(str(classes[y]),old.name)]; direct=vnts/str(classes[y])/old.name
        if direct.is_file(): p=direct
        elif len(choices)==1: p=choices[0]
        else: raise FileNotFoundError(f'Cannot uniquely resolve {old.name}, label={classes[y]}')
        rows.append((p,y,r['split'],r['group'],str(old)))
    return rows


def gtsrb_rows(root):
    train=GTSRB(str(root),split='train',download=True); test=GTSRB(str(root),split='test',download=True)
    # Same torchvision sample ordering and torch.randperm as actual Lab04 cell 24.
    if len(train)!=26640 or len(test)!=12630: raise ValueError(f'Lab04 expected train=26640/test=12630, got {len(train)}/{len(test)}; verify dataset version')
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(42)).tolist(); cut=int(.8*len(perm))
    val=[(Path(train._samples[i][0]),int(train._samples[i][1]),'val','',str(i)) for i in perm[cut:]]
    return val+[(Path(p),int(y),'test','',str(i)) for i,(p,y) in enumerate(test._samples)]


def graph(source,bundle,variant,fallback):
    dest=bundle/MODELS[variant]
    try: model=onnx.load(str(source),load_external_data=True)
    except Exception:
        if fallback is None or not fallback.is_file(): raise
        source=fallback; model=onnx.load(str(source),load_external_data=True)
    # Embed external data for these small CNNs, retaining source graph hash for provenance.
    onnx.external_data_helper.convert_model_from_external_data(model)
    onnx.save_model(model,str(dest),save_as_external_data=False)
    onnx.checker.check_model(str(dest))
    spec=model.graph.input[0]; output=model.graph.output[0]
    def shape(v): return [int(d.dim_value) if d.HasField('dim_value') else d.dim_param or 'dynamic' for d in v.type.tensor_type.shape.dim]
    ops=dict(collections.Counter(n.op_type for n in model.graph.node))
    if variant=='int8' and not all(x in ops for x in ('QuantizeLinear','DequantizeLinear')): raise ValueError('Expected QDQ graph')
    return {'file':dest.name,'sha256':sha(dest),'source_sha256':sha(source),'bytes':dest.stat().st_size,'opset':{x.domain or 'ai.onnx':int(x.version) for x in model.opset_import},'operators':ops,'external_data':[],'input_name':spec.name,'input_shape':shape(spec),'input_dtype':onnx.TensorProto.DataType.Name(spec.type.tensor_type.elem_type),'output_name':output.name,'output_shape':shape(output),'output_dtype':onnx.TensorProto.DataType.Name(output.type.tensor_type.elem_type)}


def build(ds,lab3,lab4,root,vnts,groot):
    source=lab4/'artifacts'/f'edge_{ds}'; b=root/'bundles'/ds; b.mkdir(parents=True,exist_ok=True)
    c=read(source/'model_contract.json'); c['source_lab']='Lab04'; c['dataset']=ds.upper(); c['input']['shape']=['N',3,48,48]; c['input']['dtype']='float32'; c['input']['color']='RGB'; c['input']['layout']='NCHW'; c['output']['index_to_label']={str(i):str(v) for i,v in enumerate(c['output']['class_names'])}
    c['golden_thresholds']={'tensor_max_abs':1e-6,'fp32_logit_max_abs':1e-3,'fp32_top1_agreement':1.0,'int8':'diagnostic; validation Macro-F1 drop <= 0.02'}
    c['runtime']={'provider':'CPUExecutionProvider','batch':1,'threads_to_test':[1,2,4]}; c['source_checkpoint_sha256']=sha(source/'source_state_dict.pth'); c['checkpoint']='source checkpoint retained in original Lab04 archive; not deployed to target'
    fp=lab4/'onnx/fp32'/f'{ds}_fp32.onnx'; q=c['quantization']; int8=lab4/'onnx/int8'/f'{ds}_{q["method"].lower()}_{q["samples"]}_qdq.onnx'
    c['graphs']={v:graph(source/MODELS[v],b,v,fp if v=='fp32' else int8) for v in MODELS}; c['onnx']={'fp32_path':MODELS['fp32'],'path':MODELS['int8'],'execution_provider':'CPUExecutionProvider'}
    for v,g in c['graphs'].items():
        if g['input_dtype']!='FLOAT' or g['input_shape'][1:]!=[3,48,48] or g['output_shape'][-1]!=len(c['output']['class_names']) or g['input_name']!=c['input']['name'] or g['output_name']!=c['output']['name']: raise ValueError(f'Graph/contract mismatch {ds} {v}')
    refs=lab4/'report'/f'{ds}_torch_vs_onnx.json'; c['lab04_numerical_reference']=read(refs) if refs.is_file() else None
    rows=vnts_rows(lab3,vnts,c) if ds=='vnts' else gtsrb_rows(groot)
    expected={'val':1162,'test':1119} if ds=='vnts' else {'val':5328,'test':12630}
    if dict(collections.Counter(r[2] for r in rows))!=expected: raise ValueError(f'{ds} split differs from executed Lab04: expected {expected}')
    manifest=[]
    for i,(p,y,split,group,origin) in enumerate(rows):
        rel=f'images/{split}/{i:06d}{p.suffix.lower()}'; dest=b/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
        manifest.append({'id':i,'path':rel,'label':y,'split':split,'group':group,'source_id':origin,'sha256':sha(dest)})
    writecsv(b/'samples.csv',manifest); counts=dict(collections.Counter(r['split'] for r in manifest)); c['dataset_manifest_sha256']=sha(b/'samples.csv'); c['split_counts']=counts; c['split_provenance']='Lab03 vnts_split.csv (group split)' if ds=='vnts' else 'Lab04 torchvision GTSRB train, torch.randperm seed 42, 80/20; official test 12630'; c['source_split_sha256']=sha(lab3/'report/vnts_split.csv') if ds=='vnts' else None
    dump(b/'contract.json',c)
    val=[r for r in manifest if r['split']=='val']; rng=np.random.default_rng(42)
    if len(val)<32: raise ValueError('Need at least 32 validation images')
    selected=[val[i] for i in rng.choice(len(val),32,replace=False)]
    tensors=np.concatenate([reference_preprocess(b/r['path'],c) for r in selected]); s,_=session(b,'fp32',1); logits=np.concatenate([predict(s,x[None]) for x in tensors]); np.savez_compressed(b/'golden.npz',tensors=tensors,logits=logits,paths=np.asarray([r['path'] for r in selected]),labels=np.asarray([r['label'] for r in selected]))
    c['golden_sha256']=sha(b/'golden.npz'); c['golden_reference']='Host ONNX FP32, Lab04 PIL preprocessing, 32 validation images, seed 42'; dump(b/'contract.json',c)
    result=golden(b); writecsv(root/'outputs'/'host'/f'{ds}_golden.csv',result)
    if result[0]['status']!='PASS': raise RuntimeError(f'Host golden failure {ds}')
    print(ds,counts,'golden:',result[0]['status'],flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('/kaggle/input')); p.add_argument('--root',type=Path,required=True); p.add_argument('--lab3',type=Path); p.add_argument('--lab4',type=Path); p.add_argument('--vnts',type=Path); p.add_argument('--gtsrb-root',type=Path,required=True); a=p.parse_args()
    cache=a.root.parent/'Lab05_import'; lab3=locate(a.lab3 or a.input,'final_model/model_info.json','lab03',cache/'lab3'); lab4=locate(a.lab4 or a.input,'artifacts/edge_vnts/model_contract.json','lab04',cache/'lab4'); vnts=a.vnts or next((p for p in a.input.rglob('vnts_classification') if p.is_dir()),None)
    if vnts is None: raise FileNotFoundError('Add VNTS vnts_classification dataset')
    print('Lab3:',lab3,'Lab4:',lab4,'VNTS:',vnts,flush=True)
    for ds in DATASETS: build(ds,lab3,lab4,a.root,vnts,a.gtsrb_root)
    print('Portable bundles ready:',a.root)
if __name__=='__main__': main()
