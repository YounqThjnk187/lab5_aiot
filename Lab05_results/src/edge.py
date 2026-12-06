"""Lab05: portable ONNX Runtime CPU inference. No training stack required on target."""
import argparse, csv, hashlib, json, platform, time, sys, gc, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
import psutil

ROOT=Path(__file__).resolve().parents[1]
MODELS={'fp32':'model_fp32.onnx','int8':'model_int8_qdq.onnx'}
DATASETS=('vnts','gtsrb')

def dump(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def writecsv(path,rows):
    if not rows: return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def samples(bundle,split):
    with (bundle/'samples.csv').open(encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['split']==split]
def contract(bundle): return read(bundle/'contract.json')

def preprocess(rgb,c,mode='correct'):
    """RGB PIL image -> resize bilinear -> CHW uint8 -> NCHW float32 -> normalize."""
    spec=c['input']; h,w=spec['shape'][-2:]
    a=np.asarray(rgb.convert('RGB').resize((w,h),Image.Resampling.BILINEAR),dtype=np.uint8)
    if mode=='bgr': a=a[:,:,::-1]
    x=a.transpose(2,0,1)[None].astype(np.float32)/255.0
    if mode!='no_norm':
        norm=spec['normalization']; mean=np.asarray(norm['mean'],np.float32).reshape(1,3,1,1); std=np.asarray(norm['std'],np.float32).reshape(1,3,1,1)
        x=(x-mean)/std
    return np.ascontiguousarray(x,dtype=np.float32)
def decode(p):
    with Image.open(p) as im: return im.convert('RGB')
def session(bundle,variant,threads):
    c=contract(bundle); p=bundle/MODELS[variant]
    expected=c['graphs'][variant]['sha256']
    if sha(p)!=expected: raise ValueError(f'Hash mismatch: {p}')
    for item in c['graphs'][variant].get('external_data',[]):
        if sha(bundle/item['path'])!=item['sha256']: raise ValueError('External weight hash mismatch')
    opts=ort.SessionOptions(); opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    start=time.perf_counter(); s=ort.InferenceSession(str(p),sess_options=opts,providers=['CPUExecutionProvider']); startup=(time.perf_counter()-start)*1000
    inp=s.get_inputs()[0]; out=s.get_outputs()[0]
    if inp.type!='tensor(float)' or inp.name!=c['input']['name'] or list(inp.shape[1:])!=c['input']['shape'][1:] or out.name!=c['output']['name'] or out.type!='tensor(float)' or out.shape[-1]!=len(c['output']['class_names']):
        raise ValueError(f'Runtime contract mismatch: {inp}, {out}')
    if isinstance(inp.shape[0],int) and inp.shape[0]!=1: raise ValueError('Batch 1 not supported')
    if s.get_providers()[0]!='CPUExecutionProvider': raise RuntimeError('Unexpected execution provider')
    return s,startup

def predict(s,x): return s.run(None,{s.get_inputs()[0].name:x})[0]
def softmax(z):
    z=np.asarray(z,dtype=np.float64); e=np.exp(z-z.max()); return e/e.sum()
def error(a,b,logits=False):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64); d=a-b
    v={'max_abs':float(np.abs(d).max()),'mae':float(np.abs(d).mean()),'rmse':float(np.sqrt(np.mean(d*d)))}
    if logits: v['top1_agreement']=float(np.mean(a.argmax(-1)==b.argmax(-1)))
    return v

def golden(bundle,threads=1):
    c=contract(bundle)
    if sha(bundle/'samples.csv')!=c['dataset_manifest_sha256']: raise ValueError('Manifest hash mismatch')
    for row in samples(bundle,'val')+samples(bundle,'test'):
        if sha(bundle/row['path'])!=row['sha256']: raise ValueError(f'Image hash mismatch: {row["path"]}')
    if c.get('golden_sha256') and sha(bundle/'golden.npz')!=c['golden_sha256']: raise ValueError('Golden hash mismatch')
    g=np.load(bundle/'golden.npz',allow_pickle=False)
    x=g['tensors']; ref=g['logits']; paths=g['paths']; actual=np.concatenate([preprocess(decode(bundle/str(p)),c) for p in paths]); inp=error(x,actual)
    rows=[]
    for variant in MODELS:
        s,_=session(bundle,variant,threads)
        y=np.concatenate([predict(s,t[None]) for t in x]); y2=np.concatenate([predict(s,t[None]) for t in actual]); e=error(ref,y,True); e2=error(ref,y2,True)
        # Fixed before measurement. INT8 difference is diagnostic, not numerical equivalence.
        lim=c['golden_thresholds']; ok=inp['max_abs']<=lim['tensor_max_abs'] and e['max_abs']<=lim['fp32_logit_max_abs'] and e['top1_agreement']>=lim['fp32_top1_agreement'] and e2['max_abs']<=lim['fp32_logit_max_abs'] and e2['top1_agreement']>=lim['fp32_top1_agreement']
        rows.append({'variant':variant,'threads':threads,**{'input_'+k:v for k,v in inp.items()},**{'ref_tensor_'+k:v for k,v in e.items()},**{'actual_tensor_'+k:v for k,v in e2.items()},'status':('PASS' if ok else 'FAIL') if variant=='fp32' else 'DIAGNOSTIC'})
    return rows

def quality(y,p,n):
    cm=np.zeros((n,n),dtype=np.int64); np.add.at(cm,(y,p),1)
    tp=cm.diagonal(); support=cm.sum(1); predicted=cm.sum(0)
    f=np.divide(2*tp,support+predicted,out=np.zeros(n,float),where=(support+predicted)>0)
    # Match Lab04 sklearn macro F1: classes in union of truth and predictions.
    return {'accuracy':float(tp.sum()/len(y)),'macro_f1':float(f[(support+predicted)>0].mean())},cm

def temp():
    for p in [Path('/sys/class/thermal/thermal_zone0/temp')]:
        try: return float(p.read_text().strip())/1000
        except (OSError,ValueError): pass
    return None

def command(args):
    try: return subprocess.check_output(args,stderr=subprocess.DEVNULL,text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError): return None

def env():
    p=Path('/proc/device-tree/model'); board=p.read_bytes().decode(errors='replace').strip('\x00') if p.exists() else None
    return {'platform':platform.platform(),'machine':platform.machine(),'board':board,'python':platform.python_version(),'ort':ort.__version__,'numpy':np.__version__,'provider':'CPUExecutionProvider','logical_cpus':os.cpu_count(),'governor':command(['cat','/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor']),'throttled':command(['vcgencmd','get_throttled']),'power_mode':'not measured; governor recorded if available'}

def stats(values):
    a=np.asarray(values,float); return dict(mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),max=float(a.max()))

def evaluate(bundle,variant,threads,split,out,repeats=3,mode='correct'):
    rows=samples(bundle,split); c=contract(bundle); n=len(c['output']['class_names']); proc=psutil.Process(); start_temp=temp()
    if not rows: raise ValueError(f'Empty {split} split')
    s,startup=session(bundle,variant,threads)
    x=preprocess(decode(bundle/rows[0]['path']),c,mode)
    for _ in range(20): predict(s,x)
    warmrss=proc.memory_info().rss; peak=warmrss; timing=[]; frames=[]; wall=0; truths=[]; preds=[]; wrong=[]; classes=c['output']['class_names']
    for repeat in range(repeats):
        begin=time.perf_counter()
        for i,row in enumerate(rows):
            t0=time.perf_counter(); im=decode(bundle/row['path']); t1=time.perf_counter(); x=preprocess(im,c,mode); t2=time.perf_counter(); z=predict(s,x)[0]; t3=time.perf_counter(); p=softmax(z); pred=int(p.argmax()); conf=float(p[pred]); t4=time.perf_counter()
            timing.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000,(t4-t3)*1000,(t4-t0)*1000])
            peak=max(peak,proc.memory_info().rss)
            if repeat==0:
                y=int(row['label']); truths.append(y); preds.append(pred)
                if y!=pred: wrong.append({'path':row['path'],'true_index':y,'true_label':classes[y],'pred_index':pred,'pred_label':classes[pred],'confidence':conf,'top2_margin':float(np.sort(p)[-1]-np.sort(p)[-2])})
        duration=time.perf_counter()-begin; wall+=duration; frames.append({'repeat':repeat+1,'frames':len(rows),'wall_s':duration,'fps':len(rows)/duration,'temp_c':temp()})
    q,cm=quality(np.asarray(truths),np.asarray(preds),n)
    tag=f'{c["dataset"].lower()}_{split}_{variant}_t{threads}_{mode}'; out=Path(out); out.mkdir(parents=True,exist_ok=True)
    np.savetxt(out/f'{tag}_confusion.csv',cm,fmt='%d',delimiter=',')
    writecsv(out/f'{tag}_recall.csv',[{'index':i,'label':classes[i],'support':int(cm[i].sum()),'recall':float(cm[i,i]/cm[i].sum()) if cm[i].sum() else None} for i in range(n)])
    writecsv(out/f'{tag}_errors.csv',wrong); writecsv(out/f'{tag}_runs.csv',frames)
    a=np.asarray(timing); names=['decode','preprocess','infer','postprocess','total']; summary={f'{name}_{k}_ms':v for j,name in enumerate(names) for k,v in stats(a[:,j]).items()}
    np.savez_compressed(out/f'{tag}_timings.npz',ms=a,stages=np.asarray(names))
    # RSS is sampled process memory (not isolated model RAM), not absolute continuous maximum.
    result={'dataset':c['dataset'],'split':split,'variant':variant,'threads':threads,'mode':mode,'samples':len(rows),'repeats':repeats,**q,**summary,'fps':len(rows)*repeats/wall,'startup_ms':startup,'artifact_bytes':c['graphs'][variant]['bytes'],'rss_after_warmup_bytes':warmrss,'rss_sampled_max_bytes':peak,'temp_start_c':start_temp,'temp_end_c':temp(),'provider':s.get_providers()[0],'runtime':ort.__version__,'display':'none (image benchmark)'}
    print(tag, f'F1={q["macro_f1"]:.4f}, total p95={summary["total_p95_ms"]:.2f} ms',flush=True)
    del s; gc.collect(); return result

def benchmark(root,out,phase):
    out.mkdir(parents=True,exist_ok=True); dump(out/'environment.json',env()); rows=[]
    if phase=='validation':
        if (out/'test.csv').exists(): raise RuntimeError('Test already measured. Use a new --out for a separately registered experiment; do not tune on test.')
        locks={}
        for ds in DATASETS:
            b=root/'bundles'/ds
            g=golden(b); writecsv(out/f'{ds}_golden.csv',g)
            if g[0]['status']!='PASS': raise RuntimeError(f'Golden FP32 failed: {ds}')
            # Full validation per variant and thread; all runs batch 1, 20 warmup, 3 repeats.
            r=[evaluate(b,v,t,'val',out) for v in MODELS for t in (1,2,4)]; rows+=r
            fp=max(x['macro_f1'] for x in r if x['variant']=='fp32')
            eligible=[x for x in r if x['total_p95_ms']<=100 and fp-x['macro_f1']<=.02]
            selected=min(eligible,key=lambda x:(x['artifact_bytes'],x['total_p95_ms'])) if eligible else min(r,key=lambda x:(-x['macro_f1'],x['total_p95_ms']))
            # Register a common thread for both precisions in test, and the selected configuration.
            locks[ds]={'variant':selected['variant'],'threads':selected['threads'],'constraints_met':bool(eligible),'fp32_val_f1':fp,'max_pipeline_p95_ms':100,'max_macro_f1_drop':.02,'graph_hashes':{v:contract(b)['graphs'][v]['sha256'] for v in MODELS},'manifest_sha256':sha(b/'samples.csv')}
        writecsv(out/'validation.csv',rows); dump(out/'locked.json',locks); print('LOCKED BEFORE TEST',json.dumps(locks,indent=2))
    else:
        locks=read(out/'locked.json')
        for ds in DATASETS:
            b=root/'bundles'/ds; lock=locks[ds]; c=contract(b)
            if sha(b/'samples.csv')!=lock['manifest_sha256'] or any(c['graphs'][v]['sha256']!=lock['graph_hashes'][v] for v in MODELS): raise ValueError('Bundle changed after locking')
            if ds=='gtsrb' and len(samples(b,'test'))!=12630: raise ValueError('GTSRB official test requires 12630 images')
            for v in MODELS: rows.append(evaluate(b,v,lock['threads'],'test',out))
        writecsv(out/'test.csv',rows)
        # Portable Lab6 handoff, including references and selected FP32/INT8 graph, not a MCU runtime.
        import shutil
        for ds in DATASETS:
            b=root/'bundles'/ds; lock=locks[ds]; v=lock['variant']; dest=out/'lab6'/ds; dest.mkdir(parents=True,exist_ok=True)
            for p in ['contract.json','golden.npz',*MODELS.values()]: shutil.copy2(b/p,dest/p)
            for graph_variant in MODELS:
                for item in contract(b)['graphs'][graph_variant].get('external_data',[]):
                    p=item['path']; (dest/p).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(b/p,dest/p)
            g=np.load(b/'golden.npz',allow_pickle=False)
            for p in g['paths']:
                p=str(p); (dest/p).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(b/p,dest/p)
            dump(dest/'selected.json',lock)
        print('Test results and Lab6 handoff saved:',out)

class Decision:
    def __init__(self,t,n): self.t=t; self.n=n; self.last=None; self.count=0
    def update(self,pred,conf):
        if conf<self.t: self.last=None; self.count=0; return 'UNKNOWN'
        self.count=self.count+1 if self.last==pred else 1; self.last=pred
        return pred if self.count>=self.n else 'UNKNOWN'

def video(root,out,ds,source,threshold,n,roi_fraction,seconds,display,record,video_role):
    import cv2
    b=root/'bundles'/ds; c=contract(b); lock=read(out/'locked.json')[ds]; s,startup=session(b,lock['variant'],lock['threads']); classes=c['output']['class_names']
    camera=source.isdecimal(); cap=cv2.VideoCapture(int(source) if camera else source)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {source}')
    fps_src=cap.get(cv2.CAP_PROP_FPS); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); proc=psutil.Process(); rssmax=0
    z=np.zeros((1,*c['input']['shape'][1:]),np.float32)
    for _ in range(20): predict(s,z)
    warmrss=proc.memory_info().rss; rssmax=warmrss; start_temp=temp(); d=Decision(threshold,n); rows=[]; start=time.perf_counter(); last_sec=-1; temps=[]; writer=None; prev_frames=0; prev_elapsed=0.0
    try:
        while True:
            t0=time.perf_counter()
            if seconds and t0-start>=seconds: break
            ok,frame=cap.read(); t1=time.perf_counter()
            if not ok: break
            h,w=frame.shape[:2]; side=max(1,int(min(h,w)*roi_fraction)); x0=(w-side)//2; y0=(h-side)//2
            rgb=cv2.cvtColor(frame[y0:y0+side,x0:x0+side],cv2.COLOR_BGR2RGB); x=preprocess(Image.fromarray(rgb),c); t2=time.perf_counter()
            z=predict(s,x)[0]; t3=time.perf_counter(); p=softmax(z); idx=int(p.argmax()); conf=float(p[idx]); dec=d.update(str(idx),conf); t4=time.perf_counter()
            label='UNKNOWN' if dec=='UNKNOWN' else classes[int(dec)]
            cv2.rectangle(frame,(x0,y0),(x0+side,y0+side),(0,255,0),2); cv2.putText(frame,f'{label} {conf:.2f}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
            if display: cv2.imshow('Lab05 ROI classifier',frame); key=cv2.waitKey(1)&255
            else: key=-1
            t5=time.perf_counter(); i=len(rows); elapsed=t5-start
            # Saved-video event timestamps use media time; live camera uses elapsed processing time.
            media_ms=(i*1000/fps_src) if not camera and fps_src>0 else (t1-start)*1000
            rows.append(dict(frame=i,time_ms=media_ms,elapsed_ms=elapsed*1000,pred_index=idx,confidence=conf,decision=dec,capture_ms=(t1-t0)*1000,preprocess_ms=(t2-t1)*1000,infer_ms=(t3-t2)*1000,postprocess_ms=(t4-t3)*1000,display_ms=(t5-t4)*1000,total_ms=(t5-t0)*1000))
            rssmax=max(rssmax,proc.memory_info().rss)
            if int(elapsed)//10!=last_sec:
                last_sec=int(elapsed)//10; temps.append({'elapsed_s':elapsed,'frames':i+1,'fps_cumulative':(i+1)/elapsed,'fps_interval':(i+1-prev_frames)/max(elapsed-prev_elapsed,1e-9),'temp_c':temp()}); prev_frames=i+1; prev_elapsed=elapsed
            if record:
                if writer is None:
                    writer=cv2.VideoWriter(str(out/f'{ds}_{video_role}_overlay.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps_src if fps_src>0 else 20,(w,h))
                    if not writer.isOpened(): raise RuntimeError('Cannot open output video writer')
                writer.write(frame)
            if key==ord('q'): break
    finally:
        cap.release()
        if writer is not None: writer.release()
        if display: cv2.destroyAllWindows()
    if not rows: raise RuntimeError('No frames processed')
    duration=time.perf_counter()-start; tag=f'{ds}_{video_role}'; writecsv(out/f'{tag}_frames.csv',rows); writecsv(out/f'{tag}_thermal.csv',temps)
    summary={k:stats([r[k] for r in rows]) for k in ('capture_ms','preprocess_ms','infer_ms','postprocess_ms','display_ms','total_ms')}
    dump(out/f'{tag}_summary.json',{'dataset':ds,'source':source,'source_sha256':None if camera else sha(source),'variant':lock['variant'],'threads':lock['threads'],'threshold':threshold,'consecutive':n,'roi_fraction':roi_fraction,'frames':len(rows),'duration_s':duration,'fps':len(rows)/duration,'width':width,'height':height,'source_fps':fps_src,'startup_ms':startup,'rss_warmup_bytes':warmrss,'rss_sampled_max_bytes':rssmax,'temp_start_c':start_temp,'temp_end_c':temp(),'throttled':command(['vcgencmd','get_throttled']),'display':display,'record':record,'stage_stats':summary,'notes':'Media time assumes constant FPS; sensor latency not measured; encoding excluded from stage totals but included in wall FPS.'})
    print('Video results:',tag,'duration',duration,'FPS',len(rows)/duration)

def event_scores(frames,events,t,n,deadline):
    d=Decision(t,n); decisions=[d.update(str(r['pred_index']),float(r['confidence'])) for r in frames]; details=[]
    for ev in events:
        start,end=float(ev['start_ms']),float(ev['end_ms']); label=str(ev['label_index']); points=[(float(r['time_ms']),dec) for r,dec in zip(frames,decisions) if start<=float(r['time_ms'])<end]
        if not points: raise ValueError(f'Event {ev["event_id"]} has no frames')
        known=label!='UNKNOWN'; correct=[ts for ts,dec in points if dec==label and ts-start<=deadline] if known else []
        details.append({'event_id':ev['event_id'],'known':known,'false_accept':int(not known and any(dec!='UNKNOWN' for _,dec in points)),'false_reject':int(known and not correct),'wrong_class':int(known and any(dec not in (label,'UNKNOWN') for _,dec in points)),'delay_ms':correct[0]-start if correct else None})
    nk=sum(r['known'] for r in details); nu=len(details)-nk; fa=sum(r['false_accept'] for r in details); fr=sum(r['false_reject'] for r in details); delays=[r['delay_ms'] for r in details if r['delay_ms'] is not None]
    return {'threshold':t,'consecutive':n,'known_events':nk,'unknown_events':nu,'false_accept':fa,'false_reject':fr,'wrong_class':sum(r['wrong_class'] for r in details),'false_accept_rate':fa/nu if nu else None,'false_reject_rate':fr/nk if nk else None,'mean_delay_ms':float(np.mean(delays)) if delays else None},details

def events(out,ds,role,annotations):
    with open(annotations,encoding='utf-8-sig') as f: ev=list(csv.DictReader(f))
    with (out/f'{ds}_{role}_frames.csv').open() as f: frames=list(csv.DictReader(f))
    summary=read(out/f'{ds}_{role}_summary.json'); deadline=1000
    # Events must be nonoverlapping, have valid labels (indices, not class folder names).
    classes=52 if ds=='vnts' else 43
    ev.sort(key=lambda e:float(e['start_ms']))
    if not ev or len({e['event_id'] for e in ev})!=len(ev): raise ValueError('Unique event ids required')
    for i,e in enumerate(ev):
        if not 0<=float(e['start_ms'])<float(e['end_ms']) or (i and float(e['start_ms'])<float(ev[i-1]['end_ms'])) or (e['label_index']!='UNKNOWN' and not 0<=int(e['label_index'])<classes): raise ValueError('Invalid event annotations')
    lockpath=out/f'{ds}_decision_lock.json'
    writecsv(out/f'{ds}_{role}_annotations.csv',ev)
    if role=='dev':
        if (out/f'{ds}_decision_test.json').exists(): raise RuntimeError('Independent evaluation already measured; do not retune.')
        if not summary['source_sha256']: raise ValueError('Development must use a saved video')
        results=[event_scores(frames,ev,t,n,deadline)[0] for t in (.6,.8,.9) for n in (1,3,5)]
        if not results[0]['known_events'] or not results[0]['unknown_events']: raise ValueError('Development clip needs known and unknown events')
        best=min(results,key=lambda r:(r['false_accept_rate']+r['false_reject_rate'],r['false_accept_rate'],r['mean_delay_ms'] if r['mean_delay_ms'] is not None else float('inf')))
        writecsv(out/f'{ds}_decision_sweep.csv',results); dump(lockpath,{**best,'deadline_ms':deadline,'source_sha256':summary['source_sha256'],'variant':summary['variant'],'threads':summary['threads'],'roi_fraction':summary['roi_fraction']}); print('Decision locked:',best)
    else:
        lock=read(lockpath)
        if not summary['source_sha256'] or not lock['source_sha256'] or summary['source_sha256']==lock['source_sha256']: raise ValueError('Independent evaluation video file required')
        if any(summary[k]!=lock[k] for k in ('variant','threads','roi_fraction','threshold','consecutive')): raise ValueError('Use locked decision settings for evaluation video')
        score,details=event_scores(frames,ev,lock['threshold'],lock['consecutive'],lock['deadline_ms'])
        if score['known_events']<20 or score['unknown_events']<10: raise ValueError('Evaluation requires >=20 known and >=10 unknown events')
        dump(out/f'{ds}_decision_test.json',score); writecsv(out/f'{ds}_decision_test_events.csv',details); print(score)

def plots(out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in ('validation','test'):
        path=out/f'{name}.csv'
        if not path.exists(): continue
        with path.open() as f: rows=list(csv.DictReader(f))
        fig,ax=plt.subplots(figsize=(11,5)); ax.bar(range(len(rows)),[float(r['total_p95_ms']) for r in rows]); ax.set_xticks(range(len(rows)),[f'{r["dataset"]}\n{r["variant"]} t{r["threads"]}' for r in rows],rotation=35,ha='right'); ax.set_ylabel('Pipeline p95 (ms)'); fig.tight_layout(); fig.savefig(out/f'{name}_p95.png',dpi=150); plt.close(fig)
    for path in out.glob('*_test_*_confusion.csv'):
        cm=np.loadtxt(path,delimiter=','); fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap='Blues'); ax.set(xlabel='Predicted index',ylabel='True index',title=path.stem); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(path.with_suffix('.png'),dpi=150); plt.close(fig)
    for path in out.glob('*_thermal.csv'):
        with path.open() as f: r=list(csv.DictReader(f))
        if not r: continue
        fig,ax=plt.subplots(); ax.plot([float(x['elapsed_s']) for x in r],[float(x['fps_interval']) for x in r]); ax.set(xlabel='Elapsed seconds',ylabel='Interval FPS'); fig.tight_layout(); fig.savefig(path.with_suffix('.png'),dpi=150); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--out',type=Path,default=ROOT/'outputs'/'edge'); sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('environment'); im=sub.add_parser('image'); im.add_argument('--dataset',choices=DATASETS,default='vnts'); im.add_argument('--path'); im.add_argument('--variant',choices=MODELS,default='fp32'); g=sub.add_parser('golden'); g.add_argument('--threads',type=int,default=1)
    a=sub.add_parser('ablation'); a.add_argument('--dataset',choices=DATASETS,default='vnts')
    b=sub.add_parser('bench'); b.add_argument('phase',choices=['validation','test'])
    v=sub.add_parser('video'); v.add_argument('--dataset',choices=DATASETS,default='vnts'); v.add_argument('--source',required=True); v.add_argument('--threshold',type=float,default=.8); v.add_argument('--consecutive',type=int,default=3); v.add_argument('--roi',type=float,default=.65); v.add_argument('--seconds',type=float,default=0); v.add_argument('--display',action='store_true'); v.add_argument('--record',action='store_true'); v.add_argument('--role',choices=['dev','eval','camera','smoke'],required=True)
    e=sub.add_parser('events'); e.add_argument('--dataset',choices=DATASETS,default='vnts'); e.add_argument('--role',choices=['dev','eval'],required=True); e.add_argument('--annotations',required=True); sub.add_parser('plots')
    args=p.parse_args(); root=args.root; out=args.out; out.mkdir(parents=True,exist_ok=True)
    if args.action=='environment': print(json.dumps(env(),indent=2)); dump(out/'environment.json',env())
    elif args.action=='image':
        b=root/'bundles'/args.dataset; c=contract(b); path=Path(args.path) if args.path else b/samples(b,'val')[0]['path']; ss,_=session(b,args.variant,1); p=softmax(predict(ss,preprocess(decode(path),c))[0]); i=int(p.argmax()); result={'path':str(path),'index':i,'label':c['output']['class_names'][i],'confidence':float(p[i])}; print(result); dump(out/f'{args.dataset}_image_demo.json',result)
    elif args.action=='golden':
        for ds in DATASETS:
            rows=golden(root/'bundles'/ds,args.threads); writecsv(out/f'{ds}_golden.csv',rows); print(ds,rows)
            if rows[0]['status']!='PASS': raise RuntimeError('FP32 golden failed')
    elif args.action=='ablation':
        rows=[evaluate(root/'bundles'/args.dataset,'fp32',1,'val',out,1,m) for m in ('correct','bgr','correct')]; writecsv(out/f'{args.dataset}_ablation.csv',rows)
    elif args.action=='bench': benchmark(root,out,args.phase)
    elif args.action=='video':
        if not 0<args.roi<=1 or not 0<=args.threshold<=1 or args.consecutive<1: p.error('Invalid ROI/threshold/consecutive')
        video(root,out,args.dataset,args.source,args.threshold,args.consecutive,args.roi,args.seconds,args.display,args.record,args.role)
    elif args.action=='events': events(out,args.dataset,args.role,args.annotations)
    elif args.action=='plots': plots(out)
if __name__=='__main__': main()
