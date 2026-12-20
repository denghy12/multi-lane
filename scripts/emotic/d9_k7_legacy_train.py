"""Historical B5-C3 shuffle, Full augmentation and dynamic FP16 for the K7 triplets."""
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from multi_lane.track_a import runner as r
from multi_lane.track_a.r1_crossvit_experiment import read, write, sha, source_runs
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_tenfold_prefetch import PrefetchedLoader

PROTOCOL = "b5legacy"
K7 = Path("../multi-lane-main-d9-fold-count/output/d9_fold_count_eight/seed1/k7/formal")
REFERENCE = Path("../multi-lane-main-d9-eight-factors/output/d9_eight_factors/seed1/formal/000")
INIT = Path("../multi-lane-main-d9-task0-factors/output/d9_task0_factors/seed1/init72/formal/000")
VIEWS = ("full", "person", "face")
CACHE_BATCH = 64


def digest(values):
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def history(task):
    return read(REFERENCE/f"task{task}/history.json")


def use_legacy_pixels(source, inputs, train):
    for view, path in source_runs(inputs.reference_root).items():
        c = read(path/"config.json")
        own, evidence = r.build_transforms(
            "none", c["train_crop_scale"], input_mode=c["input_mode"],
            person_transform_mode=c["person_transform_mode"],
            person_color_jitter_strength=c["person_color_jitter_strength"],
            person_color_jitter_probability=c["person_color_jitter_probability"])
        if train:
            source.transforms_by_view[view] = (own, evidence)
        else:
            source.transforms[view] = evidence


def streams(initial):
    # torch 2.0 DataLoader first draws a worker seed, then RandomSampler draws
    # its own seed. Validation and Test each advance the CPU generator once.
    g = torch.Generator().set_state(initial)
    def draw():
        return torch.empty((), dtype=torch.int64).random_(generator=g).item()
    result = []
    for task in range(8):
        epochs = []
        for _ in range(30):
            state = g.get_state()
            draw()
            epochs.append((state, draw()))
        draw()
        draw()
        result.append(epochs)
    return result


def partition(args, inputs, source):
    from scripts.emotic.d9_stack_protocol_train_partition import make_manifest
    from scripts.emotic.d9_full_train_oof_stage1 import write_identity
    old = read(K7/"folds.json")
    seal = read(K7/"eight/validation_seal.json")["inputs"]
    for t in range(8):
        meta = K7/"fit"/f"task{t}.json"
        if sha(meta) != seal[f"fit/task{t}.json"] or sha(K7/"folds.json") != read(meta)["identity"]["sources"][
                str((K7/"folds.json").relative_to(K7.parents[4]))]:
            raise ValueError("Changed reference folds")
    if args.mode == "formal":
        manifest = dict(old, protocol=args.protocol, original_folds_sha256=sha(K7/"folds.json"))
    else:
        manifest = make_manifest(source, args.protocol, args.mode)
        for f, previous in zip(manifest["folds"], old["folds"]):
            assert set(f["holdout_images"]) <= set(previous["holdout_images"])
    write_identity(args.root/"folds.json", manifest)
    if args.protocol == "b5nocvc":
        # Reuse only the signed original IDs. Keep the current initialization and transforms.
        return
    init_file = args.root.parent/"init.pt"
    if init_file.exists():
        return
    opts = dict(branches=training.branch_configs(inputs), seed=1, clip_checkpoint=str(inputs.clip_checkpoint),
                mode="sample_full", branches_only=True)
    r.set_seed(1, True)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(72)
        full = training.model_from_config(opts["branches"]["full"], inputs.clip_checkpoint)
        stream = torch.get_rng_state()
        names = ["selectors", *[f"prompts.{i}" for i in range(5)], "head.weight", "head.bias"]
        params = dict(full.named_parameters())
        fingerprint = hashlib.sha256(b"".join(params[k].detach().cpu().numpy().tobytes() for k in names)).hexdigest()
        assert fingerprint == read(INIT/"config.json")["init_sha256"], fingerprint
        model = training.make_model(opts)
        for branch in model.branches.values():
            for k in names:
                torch.testing.assert_close(dict(branch.named_parameters())[k],params[k],rtol=0,atol=0)
    finally:
        torch.set_num_threads(previous)
    schedule = streams(stream)
    for t, epochs in enumerate(schedule):
        rows, _ = r.fit_calibration_indices(source,r.task_indices(t),0.)
        ids = [source.sample_ids[i] for i in rows]
        expected = history(t)
        assert len(epochs)==len(expected)==30
        for (_,seed), entry in zip(epochs,expected):
            order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
            assert digest([ids[i] for i in order]) == entry["order"], (t,entry["epoch"])
    training.save_atomic(init_file, dict(**training.snapshot(model),stream=stream,initial_sha256=fingerprint))
    print("Matched historical initialization and 240 full-data permutations",fingerprint,flush=True)


class Evidence(Dataset):
    """Unaugmented frozen senders. No labels, validation images or held-out rows."""
    def __init__(self, source, rows):
        self.s, self.rows = source, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s, j = self.s, self.rows[i]
        with Image.open(s.file_paths[j]) as image:
            x = image.convert("RGB")
        crops = x, s._crop_person(x,s.body_bboxes[j]), s._crop_face(x,j)
        return tuple(s.transforms_by_view[v][1](img) for v,img in zip(VIEWS,crops))


class Augmented(Dataset):
    def __init__(self, s, rows, classes, slots, person_pixels):
        self.s, self.rows, self.classes = s, rows, list(classes)
        self.slots, self.person_pixels = slots, person_pixels
        self.aux = None
        ops = s.transforms_by_view["person"][0].transforms
        assert isinstance(ops[1],transforms.Resize) and isinstance(ops[2],transforms.RandomHorizontalFlip)
        self.person = transforms.Compose(ops[2:])
        face = s.transforms_by_view["face"][0].transforms
        assert len(face)==4 and isinstance(face[2],transforms.RandomHorizontalFlip) and face[2].p==.5

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        s, j = self.s,self.rows[i]
        index = self.slots[j]
        with Image.open(s.file_paths[j]) as original:
            full = s.transforms_by_view["full"][0](original.convert("RGB"))
        # Keep the stochastic local crops independent of historical Full draws.
        with torch.random.fork_rng(devices=[]):
            if self.aux is None:
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x73c91)
            else:
                torch.set_rng_state(self.aux)
            person = self.person(Image.fromarray(self.person_pixels[index]))
            flip = bool(torch.rand(1) < .5)
            self.aux = torch.get_rng_state()
        y = torch.tensor([int(c in s.targets[j]) for c in self.classes],dtype=torch.float32)
        return dict(full=full, person=person, slot=index, flip=flip,
                    evidence_face_reliable=bool(s.face_reliable[j]),
                    face_training_valid=bool(s.face_training_valid[j])),y


def retry_at_scale(previous, current):
    # Never unscale a subnormal gradient using an infinite reciprocal.
    if current >= previous:
        return False
    return current >= 1.


def replay_gradients(model, x, y, classes, primary, adapters, opt):
    """Retry only a failed step. Keep the same pixels, labels and optimizer batch."""
    opt.zero_grad(set_to_none=True)
    n = len(y)
    valid = int(x['face_training_valid'].sum())
    total = y.new_zeros(2)
    # All examples and valid faces contribute at their original batch weight.
    # Retain the immutable sender cache. Recompute the trainable paths in FP32.
    with torch.autocast("cuda",enabled=False):
        for start in range(0,n,8):
            rows = slice(start,start+8)
            piece = {k:(v[rows].float() if v.is_floating_point() else v[rows]) for k,v in x.items()}
            out = model(piece,sample_branch_only=True,independent_branches=True)
            _,bce,asl = training.losses(out,y[rows],piece['face_training_valid'],
                                        n,valid,classes,protect_branches=True)
            torch.autograd.backward(bce,inputs=primary,retain_graph=True)
            torch.autograd.backward(asl,inputs=adapters)
            total += torch.stack([bce.detach(),asl.detach()])
    finite = [torch.isfinite(p.grad).all() for pg in opt.param_groups for p in pg['params']
              if p.grad is not None]
    if not finite or not torch.stack(finite).all() or not torch.isfinite(total).all():
        raise FloatingPointError("Invalid FP32 replay: optimizer not stepped")
    return total.unbind()


class Training:
    def __init__(self, model, source, populations, args):
        init = torch.load(args.root.parent/"init.pt",map_location="cpu",weights_only=True)
        for v in VIEWS:
            missing, unexpected = model.branches[v].load_state_dict(init["branches"][v],strict=False)
            assert not unexpected and all(k.startswith("visual_encoder.") for k in missing)
        self.schedule = streams(init["stream"])
        self.depth = args.prefetch
        self.source = source
        self.model = model
        self.rows = sorted(set(i for people,_ in populations for i in people))
        self.slots = {j:i for i,j in enumerate(self.rows)}
        self.patches = None
        self.verified = False
        self.expected = [history(i) for i in range(8)] if args.mode=="formal" and args.arm=="full" else None

    @torch.no_grad()
    def build(self):
        # Every slot belongs to this training complement. The sender is
        # frozen, pointwise across people, and identical across all tasks.
        s = self.source
        n = len(self.rows)
        branch = self.model.branches["person"]
        assert not any(p.requires_grad for p in branch.visual_encoder.parameters())
        blocks = list(branch.visual_encoder.transformer.resblocks)
        # The full deployment run has 2,300 more people than a fold.
        # At depth zero move raw faces to host first, retaining GPU-resident
        # features if we can still leave 8 GiB for a complete training step.
        enough = torch.cuda.mem_get_info()[0] > 3*n*196*768*2 + 8*2**30
        device = "cuda" if self.depth or enough else "cpu"
        self.patches = torch.empty((3,n,196,768),device=device,dtype=torch.float16)
        self.faces = torch.empty((n,3,224,224),dtype=torch.uint8,device=device if self.depth else "cpu")
        self.person = np.empty((n,224,224,3),dtype=np.uint8)
        loader = DataLoader(Evidence(s,self.rows),batch_size=CACHE_BATCH,num_workers=2,pin_memory=True,
                            prefetch_factor=1,generator=torch.Generator().manual_seed(1))
        print("Caching frozen training inputs",n,device,flush=True)
        start = 0
        for batch in loader:
            end = start+len(batch[0])
            self.person[start:end] = (batch[1].permute(0,2,3,1)*255).round().byte().numpy()
            self.faces[start:end].copy_((batch[2]*255).round().byte())
            with torch.autocast("cuda",dtype=torch.float16):
                for i, image in enumerate(batch):
                    z = branch._sender_patches(image.cuda(non_blocking=True),blocks,{8})[8]
                    assert z.dtype == self.patches.dtype and torch.isfinite(z).all()
                    self.patches[i,start:end].copy_(z)
            start = end
            if start%2048==0 or end==n:
                print("Cached",start,n,"GPU MiB",round(torch.cuda.memory_allocated()/2**20),flush=True)
        assert start==n

    def materialize(self, batch):
        x,y = batch
        idx = x.pop("slot")
        flip = x.pop("flip")
        if not self.depth:
            idx = idx.cpu()
            x = {k:v.cuda(non_blocking=True) for k,v in x.items()}
            y,flip = y.cuda(),flip.cuda()
        face = self.faces.index_select(0,idx).cuda().float()/255.
        x["face"] = torch.where(flip[:,None,None,None],face.flip(3),face)
        if self.patches.is_cuda and not idx.is_cuda:
            idx = idx.cuda()
        for i,v in enumerate(VIEWS):
            x["sender_"+v] = self.patches[i].index_select(0,idx).cuda()
        return x,y,idx

    @torch.no_grad()
    def verify(self,x,idx):
        # Compare the cached frozen sender outputs to direct encoding with
        # the exact same receiving pixels. No optimizer step in this check.
        direct = {k:v for k,v in x.items() if not k.startswith("sender_")}
        samples = Evidence(self.source,self.rows)
        views = list(zip(*(samples[j] for j in idx.tolist())))
        for v,images in zip(VIEWS,views):
            direct["evidence_"+v] = torch.stack(images).cuda()
        with torch.autocast("cuda",dtype=torch.float16):
            def columns(inputs):
                return self.model(inputs,sample_branch_only=True,independent_branches=True)["all_columns"]
            one,two = columns(direct),columns(x)
            if any(not torch.equal(one[v],two[v]) for v in VIEWS):
                # A shuffled batch can include rows originally encoded in a
                # shorter last batch. FP16 kernels can depend on batch shape.
                # Reconstruct precisely that original batch, with no tolerance
                # change. Non-tail rows must match direct encoding as before.
                start = len(samples) // CACHE_BATCH * CACHE_BATCH
                pos = torch.where(idx >= start)[0]
                if not len(pos) or len(idx) != CACHE_BATCH:
                    raise AssertionError("Mismatch outside a mixed cache batch")
                keep = idx < start
                for v in VIEWS:
                    torch.testing.assert_close(one[v][keep],two[v][keep],rtol=0,atol=0)
                tail = list(zip(*(samples[j] for j in range(start,len(samples)))))
                branch = self.model.branches["person"]
                blocks = list(branch.visual_encoder.transformer.resblocks)
                for v,imgs in zip(VIEWS,tail):
                    rebuilt = branch._sender_patches(torch.stack(imgs).cuda(),blocks,{8})[8]
                    torch.testing.assert_close(rebuilt,self.patches[VIEWS.index(v),start:].cuda(),
                                               rtol=0,atol=0)
                    fresh = branch._sender_patches(direct["evidence_"+v],blocks,{8})[8].contiguous()
                    fresh[pos] = rebuilt[idx[pos]-start]
                    torch.testing.assert_close(fresh,x["sender_"+v],rtol=0,atol=0)
                    direct["sender_"+v] = fresh
                one = columns(direct)
                print("Verified mixed cache batch",len(tail[0]),pos.tolist(),flush=True)
        for v in VIEWS:
            torch.testing.assert_close(one[v],two[v],rtol=0,atol=0)
        print("Fresh and cached sender logits identical",len(idx),flush=True)
        self.verified = True

    def epoch(self, rows, task, epoch, config, primary, adapters, opt, scaler):
        if self.patches is None:
            self.build()
        seed_state, sample_seed = self.schedule[task][epoch-1]
        classes = r.task_indices(task)
        ds = Augmented(self.source,rows,classes,self.slots,self.person)
        budget = config["equal_updates"]["tasks"][str(task)]["examples"]
        sampler = EqualUpdateSampler(len(rows),budget,config["batch_size"],
                                     torch.Generator().manual_seed(sample_seed),1+10000*task,epoch)
        loader = DataLoader(ds,batch_size=config["batch_size"],sampler=sampler,
                            generator=torch.Generator().set_state(seed_state),num_workers=2,
                            worker_init_fn=training.single_thread_worker,pin_memory=True,prefetch_factor=1)
        if self.depth:
            loader = PrefetchedLoader(loader,min(self.depth,len(loader)))
        self.model.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        seen, valid, reliable, retries = 0,0,0,0
        replays = []
        losses = []
        ids = []
        pixels = hashlib.sha256()
        for batch in loader:
            x,y,index = self.materialize(batch)
            if not self.verified:
                self.verify(x,index)
            ids.extend(self.source.sample_ids[self.rows[i]] for i in index.tolist())
            pixels.update((x["full"][:,:,::16,::16]*255).round().byte().cpu().numpy().tobytes())
            n = len(y)
            mask = x["face_training_valid"]
            n_valid = int(mask.sum())
            replay = None
            while True:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    outputs = self.model(x,sample_branch_only=True,independent_branches=True)
                    try:
                        _,bce,asl = training.losses(outputs,y,mask,n,n_valid,classes,protect_branches=True)
                    except FloatingPointError as err:
                        replay = str(err)
                        del outputs
                        break
                torch.autograd.backward(scaler.scale(bce), inputs=primary, retain_graph=True)
                torch.autograd.backward(scaler.scale(asl), inputs=adapters)
                previous = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                current = scaler.get_scale()
                if current >= previous:
                    break
                retries += 1
                del outputs,bce,asl
                if not retry_at_scale(previous,current):
                    replay = "gradient overflow at unit scale"
                    break
            if replay:
                bce,asl = replay_gradients(self.model,x,y,classes,primary,adapters,opt)
                opt.step()
                if scaler.get_scale() < 1.:
                    scaler.update(new_scale=1.)
                replays.append(len(losses)+1)
                print("FP32 replay",task,epoch,replays[-1],replay,flush=True)
            losses.append((bce.item(),asl.item()))
            seen += n
            valid += n_valid
            reliable += int(x["evidence_face_reliable"].sum())
        assert len(set(ids))==len(rows) and np.isfinite(losses).all()
        order, probe = digest(ids),pixels.hexdigest()
        if self.expected:
            ref = self.expected[task][epoch-1]
            assert (order,probe)==(ref["order"],ref["pixel_probe"]), (task,epoch,order,probe)
        return dict(task=task,epoch=epoch,updates=len(losses),examples=seen,valid_face=valid,
                    reliable_face=reliable,skipped=0,fp32_replay_batches=replays,fp16_retries=retries,scale=scaler.get_scale(),
                    sampling=sampler.audit,order=order,pixel_probe=probe,
                    mean_batch_losses=dict(zip(("branch_bce_sum","adapter_asl_sum"),np.mean(losses,axis=0).tolist())),
                    seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
