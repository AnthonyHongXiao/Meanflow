"""Generate fixed XL/2 comparison columns. Each model is run in a fresh process."""
import argparse, csv, json, os, hashlib, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'figures'/'opening'
OUT.mkdir(exist_ok=True)
p=argparse.ArgumentParser()
p.add_argument('family',choices=['mf','imf','alpha','beta'])
p.add_argument('--tmp',type=Path,default=HERE.parents[1]/'tmp')
p.add_argument('--ema',type=Path,help="Full Snap model EMA tensor state_dict or model.model EMA state_dict, exported from snap_xt_p0 at 6000 steps")
p.add_argument('--ema-sha256')
args=p.parse_args()
base=args.tmp.resolve()
fam=args.family
torch.set_num_threads(4)
torch.manual_seed(0)
torch.set_grad_enabled(False)
def check(path,sha):
    with path.open('rb') as fp: got=hashlib.file_digest(fp,'sha256').hexdigest()
    if got!=sha: raise ValueError(f'Unexpected SHA256 for {path.name}: {got}')
    return got
def setup(path,rev):
    assert subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()==rev
    sys.path.insert(0,str(path))
rows=list(csv.DictReader((HERE/'figures'/'samples'/'manifest.csv').open()))
cols=[r for r in rows if r['filename'].startswith('xl-09k-n1')][:8]
assert len(cols)==8
records=[]
if fam=='imf':
    repo=base/'repro-imf'
    rev='04687983e821b3ad01f54f03dc44194a33c20c54'
    setup(repo,rev)
    from imf import iMeanFlow
    from diffusers import AutoencoderKL
    assets=base/'repro-imf-assets'
    ck=assets/'imf.pth'
    digest=check(ck,'8a0b02d2fbd640e3a6d045d088946ef300314460a7e5d43bcad15d086095da67')
    decoder=check(assets/'vae/diffusion_pytorch_model.safetensors','a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815')
    m=iMeanFlow('imfDiT_XL_2').eval()
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True,mmap=True),strict=True)
    vae=AutoencoderKL.from_pretrained(assets/'vae',local_files_only=True).eval()
    mean=torch.tensor([.86488,-.27787343,.21616915,.3738409]).view(1,4,1,1)
    std=torch.tensor([4.85503674,5.31922414,3.93725398,3.9870003]).view(1,4,1,1)
else:
    repo=base/'repro-snap'
    rev='b0fef77d8bf16ac4257080c55542b3f6205a8d82'
    setup(repo,rev)
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec
    sys.modules['src']=module_from_spec(PathFinder.find_spec('src',[str(repo)]))
    from src.structs import SnapshotConfig,EasyDict
    from src.training.network_utils import load_snapshot
    from src.inference import sample
    from src.utils.misc import StackedRandomGenerator
    from omegaconf import OmegaConf
    assets=base/'repro-snap-assets'
    ck=assets/(('alphaflow' if fam=='alpha' else 'meanflow')+'-XL-2-cfg.pt')
    digest=check(ck,'6d7e0709ae6eb2093acdfb8115e3febe00657cb5bcda8d16c1c8efdacc27359f' if fam=='alpha' else 'f112e13e238ff708c6846697f0dcde56e56efd666100dbd273266330593fb36d')
    vae=assets/'sd_vae_ft_ema.pt'
    decoder=check(vae,'ccf13c280afdc160674d77da72d91b9e35a4f9b9707f36da21274cb962cfd6bb')
    cfg=SnapshotConfig(snapshot_path=str(ck),cfg_overwrites={'model':{'autoencoder_ckpt':{'snapshot_path':str(vae)}}})
    os.chdir(repo)
    m,_,exp=load_snapshot(cfg,device=torch.device('cpu'))
    m.cfg.sampling=exp.sampling
    m.eval()
    if fam=='beta':
        if not args.ema or not args.ema_sha256: raise ValueError('Specify the audited Snap 6k P0 EMA and its SHA-256.')
        digest=check(args.ema,args.ema_sha256)
        state=torch.load(args.ema,map_location='cpu',weights_only=True)
        target=m if set(m.state_dict())==set(state) else m.model
        target.load_state_dict(state,strict=True)
    c=OmegaConf.merge(OmegaConf.load('configs/sampling/base.yaml'),OmegaConf.load('configs/sampling/recflow.yaml'))
    sc=EasyDict.init_recursively(OmegaConf.to_container(c,resolve=True))
    sc.sigma_noise=1.
    sc.enable_trajectory_sampling=True
    assert sc.cfg.scale==sc.time_shifting==1 and not sc.enable_consistency_sampling
for i,row in enumerate(cols,1):
    seed,y=int(row['seed']),torch.tensor([int(row['class_id_0based'])])
    z=torch.randn(1,4,32,32,generator=torch.Generator().manual_seed(seed))
    for nfe in [1,2]:
        guide=None
        h=(.297585 if fam=='beta' else .55 if fam=='alpha' else .5) if nfe==2 else None
        if fam=='imf':
            guide=(8.,.42,.62) if nfe==1 else (4.,.36,.64)
            x=m.generate(1,SimpleNamespace(randn=lambda shape:z.clone()),nfe,*guide,labels=y)
            rgb=vae.decode(x*std+mean).sample
            assert torch.isfinite(rgb).all()
            img=((rgb+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1)[0]
        else:
            sc.num_steps=nfe
            sc.enable_consistency_sampling=(fam=='alpha' and nfe==2)
            sc.custom_t_steps=[1.,h,0.] if fam in {'beta','alpha'} and nfe==2 else None
            assert torch.equal(z,StackedRandomGenerator(torch.device('cpu'),[seed]).randn([1,1,4,32,32])[:,0])
            cond=m.construct_cond_from_labels(torch.nn.functional.one_hot(y,1000).float())
            img=sample(m,sc,[[seed]],[cond],device=torch.device('cpu'))[0,0]
            sc.custom_t_steps=None
        assert img.dtype==torch.uint8 and img.shape==(256,256,3) and img.float().std()>1
        name=f'{fam}-n{nfe}-{i:02}.png'
        Image.fromarray(img.numpy()).save(OUT/name)
        records.append(dict(file=name,seed=seed,label=int(y.item()),nfe=nfe,h=h,sampling='consistency' if fam=='alpha' and nfe==2 else 'trajectory',guidance=guide,noise_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),png_sha256=hashlib.sha256((OUT/name).read_bytes()).hexdigest()))
        print(name,flush=True)
(OUT/(fam+'.json')).write_text(json.dumps(dict(model=fam,revision=rev,checkpoint_sha256=digest,decoder_sha256=decoder,torch=torch.__version__,device='cpu',samples=records),indent=2)+'\n')
