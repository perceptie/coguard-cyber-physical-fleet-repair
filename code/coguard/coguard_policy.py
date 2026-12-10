"""Public-only CoGuard controller for the W1 PolicyHook. See MODES for wire mapping."""
from time import perf_counter_ns
import io
import numpy as np
import torch

from .actions import MODES, structured_action, wire, action_portfolio
from .graph_features import build_graph, prepare
from .hgat_model import HGATGateNet, TEMPERATURE
from .graph_features import TASK_DIM, ROBOT_DIM, STATION_DIM, CONTEXT_DIM

ABLATIONS = ("full", "always_guard", "always_optimistic", "no_imminence", "no_reconcile", "commit_blind", "no_surgical")


class CudaSingleGraph:
    """Reuse a CUDA launch graph by fleet dimensions and edge capacity.

    Padding edges connect only the isolated dummy node, excluded from all heads
    and pools. All public input bytes are replaced before every replay.
    """
    def __init__(self,net,device):
        self.net,self.device = net,device
        self.cache = {}

    @torch.inference_mode()
    def prepare(self,t,r,s,capacity):
        key = (t,r,s,capacity)
        if key in self.cache:
            return self.cache[key]
        counts = (t*TASK_DIM,r*ROBOT_DIM,s*STATION_DIM,CONTEXT_DIM)
        host = torch.zeros(sum(counts),dtype=torch.float32,pin_memory=True)
        host_idx = torch.zeros((3,capacity),dtype=torch.long,pin_memory=True)
        host_idx[:2].fill_(t+r+s)
        features,idx = host.to(self.device),host_idx.to(self.device)
        parts = features.split(counts)
        inputs = (parts[0].view(t,-1),parts[1].view(r,-1),parts[2].view(s,-1),parts[3],idx[:2],idx[2])
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.net.one_graph(*inputs,padded=True)
        stream.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured,stream=stream):
            scores = self.net.one_graph(*inputs,padded=True)
            packed = torch.cat([v.flatten() for v in scores])
        host_out = torch.empty_like(packed,device="cpu",pin_memory=True)
        f_views = [v.numpy() for v in host.split(counts)]
        result = (captured,features,idx,packed,host,host_idx,host_out,f_views,
                  np.cumsum([x.numel() for x in scores])[:-1],tuple(v.shape for v in scores[7:]))
        if len(self.cache)>=5:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = result
        return result

    def __call__(self,arrays):
        t,r,s = (len(a) for a in arrays[:3])
        edge_count = arrays[4].shape[1]
        capacity = max(256,1<<(max(1,edge_count)-1).bit_length())
        graph,features,idx,packed,host,hi,out,views,split,nodes = self.prepare(t,r,s,capacity)
        for dst,src in zip(views,arrays[:4]):
            np.copyto(dst,src.reshape(-1))
        indices = hi.numpy()
        indices[:2,:edge_count] = arrays[4]
        indices[2,:edge_count] = arrays[5]
        indices[:2,edge_count:] = t+r+s
        indices[2,edge_count:] = 0
        features.copy_(host,non_blocking=True)
        idx.copy_(hi,non_blocking=True)
        graph.replay()
        out.copy_(packed,non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        parts = np.split(out.numpy().copy(),split)
        return (*parts[:7], *(torch.from_numpy(x.reshape(shape)) for x,shape in zip(parts[7:],nodes)))


class HostActionScorer:
    """Batch small, ragged action pools on the host already used for proposal decoding.

    reduceat visits only guarded embeddings. Both dense layers use the trained
    float32 parameters and exact GELU. The final shared output bias cancels in
    the optimistic difference. This path also avoids a second GPU round trip.
    """
    def __init__(self,model):
        first,last = model.advantage[0],model.advantage[-1]
        self.weight = first.weight.detach().cpu().numpy().T.copy()
        self.bias = first.bias.detach().cpu().numpy()
        self.output = last.weight.detach().cpu().numpy().ravel().copy()
        self.offset = model.mode_offset.detach().cpu().numpy()

    def __call__(self,nodes,context,portfolio):
        tasks,resources,glimpse = (v.detach().numpy() for v in nodes)
        size,d = len(portfolio.choices),len(glimpse)
        features = np.zeros((size,self.weight.shape[0]),dtype=np.float32)
        features[:,:d] = glimpse
        selected,starts,rows,counts = [],[],[],[]
        for j,(_,ts,gs) in enumerate(portfolio.choices):
            if ts:
                features[j,3*d:4*d] = tasks[ts[0]]
            if gs:
                starts.append(len(selected))
                rows.append(j)
                counts.append(len(gs))
                selected.extend(gs)
        if selected:
            held = resources[selected]
            features[rows,d:2*d] = np.add.reduceat(held,starts,axis=0)/np.asarray(counts,np.float32)[:,None]
            features[rows,2*d:3*d] = np.maximum.reduceat(held,starts,axis=0)
        a = 4*d
        b = a+portfolio.summary.shape[1]
        c = b+len(context)
        features[:,a:b],features[:,b:c],features[:,c:] = portfolio.summary,context,portfolio.context
        hidden = features @ self.weight + self.bias
        activation = torch.nn.functional.gelu(torch.from_numpy(hidden)).numpy()
        q = activation @ self.output + portfolio.summary[:,:4] @ self.offset
        return q-q[0]


def neural_scores(net, graph, device, *, embeddings=False):
    tlen,rlen = len(graph.task),len(graph.robot)
    edges,kind = [],[]
    for k,(e,offset) in enumerate(((graph.pred,0),(graph.old,tlen),(graph.new,tlen),(graph.site,tlen+rlen))):
        a,b = e[0],e[1]+offset
        edges.extend(((a,b),(b,a)))
        kind.extend((np.full(len(a),k*2),np.full(len(a),k*2+1)))
    edge = np.stack((np.concatenate([e[0] for e in edges]),np.concatenate([e[1] for e in edges])))
    arrays = (graph.task,graph.robot,graph.station,graph.context,edge,np.concatenate(kind))
    dest = torch.device(device)
    replay = getattr(net,"inference_replay",None)
    if replay is not None:
        parts = replay(arrays)
        m,t,stop,base,keys,queries,val = parts[:7]
    else:
        operator = getattr(net,"inference_kernel",net.one_graph)
        parts = operator(*(torch.from_numpy(a).to(dest,non_blocking=True) for a in arrays))
        if dest.type == "cpu":
            m,t,stop,base,keys,queries,val = (p.detach().numpy() for p in parts[:7])
        else:
            values = torch.cat([p.flatten() for p in parts[:7]]).detach().cpu().numpy()
            m,t,stop,base,keys,queries,val = np.split(values,np.cumsum([p.numel() for p in parts[:7]])[:-1])
    scores = m,t,stop[0],base,keys.reshape(-1,32),queries.reshape(-1,32),val[0]
    return (scores,parts[7:]) if embeddings else scores


class CoGuardPolicy:
    def __init__(self, checkpoint_path, device="cpu", deterministic=True, ablation="full",
                 *, seed=0, record=False, strict_mode=False):
        if strict_mode:
            ablation = "no_reconcile"
        if ablation not in ABLATIONS:
            raise ValueError(ablation)
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(.18, 0)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.action_conditioned = True
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path,map_location="cpu",weights_only=True)
            self.model = HGATGateNet(legacy="layers.0.qkv.weight" in ckpt["model"]).to(self.device)
            self.action_conditioned = "advantage.0.weight" in ckpt["model"]
            missing, unexpected = self.model.load_state_dict(ckpt["model"],strict=False)
            if unexpected or any(k!="mode_offset" and not k.startswith("advantage.") for k in missing):
                raise ValueError("incompatible HGAT checkpoint")
            if "inference_kernel" in ckpt and self.device.type=="cpu":
                kernel = torch.jit.load(io.BytesIO(ckpt["inference_kernel"]),map_location=self.device)
                # Pay TorchScript's first-call compilation during checkpoint
                # initialization. These synthetic tensors contain no instance data.
                with torch.inference_mode():
                    for t,r,s in ((4,3,2),(60,16,4),(60,16,4)):
                        kernel(torch.zeros(t,TASK_DIM),torch.zeros(r,ROBOT_DIM),torch.zeros(s,STATION_DIM),
                               torch.zeros(CONTEXT_DIM),torch.tensor([[0,1,t,t+1],[t,t+1,0,1]]),torch.arange(4))
                object.__setattr__(self.model,"inference_kernel",kernel)
        else:
            self.model = HGATGateNet().to(self.device)
        self.model.eval()
        if self.device.type=="cuda":
            replay = CudaSingleGraph(self.model,self.device)
            replay.prepare(60,16,4,1024)
            object.__setattr__(self.model,"inference_replay",replay)
        self.scorer = HostActionScorer(self.model) if checkpoint_path is not None and self.action_conditioned else None
        self.ablation, self.record = ablation,record
        self.rng = None if deterministic else np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.history, self.trajectory = [], []
        self.previous = None
        self.retry = 0

    @torch.inference_mode()
    def __call__(self, public, snap, timing):
        start = perf_counter_ns()
        # Hook has no wave/retry ID. Infer repeated attempts from public epoch and deadlines.
        identity = (id(public),snap.epoch,snap.deadlines,snap.weights)
        self.retry = (min(self.retry+1,timing.max_retries) if self.previous is not None and
                      identity == self.previous[0] and snap.now > self.previous[1] else 0)
        self.previous = (identity,snap.now)
        candidate, frame = prepare(public,snap,timing,blind=self.ablation=="commit_blind")
        if candidate == snap.plan:
            self.history.append(dict(mode="none",neural_ms=0.,feature_ms=0.,decode_ms=0.,
                                     total_ms=(perf_counter_ns()-start)/1e6))
            return candidate,"none",(),timing
        prep_end = perf_counter_ns()
        graph = build_graph(public,snap,candidate,timing,frame,self.retry,prune=self.ablation != "no_imminence")
        graph_end = perf_counter_ns()
        if self.action_conditioned:
            scores, nodes = neural_scores(self.model,graph,self.device,embeddings=True)
        else:
            scores = neural_scores(self.model,graph,self.device)
        net_end = perf_counter_ns()
        score_ms = 0.
        if self.action_conditioned:
            portfolio = action_portfolio(graph,public,snap,candidate,timing,frame,scores,self.ablation)
            if self.scorer is None:
                self.scorer = HostActionScorer(self.model)
            before_score = perf_counter_ns()
            advantage = self.scorer(nodes,graph.context,portfolio)
            logits = advantage.astype(np.float64)/TEMPERATURE
            score_ms = (perf_counter_ns()-before_score)/1e6
            logits[~portfolio.legal] = -np.inf
            prob = np.exp(logits-logits.max())
            prob /= prob.sum()
            j = int(np.argmax(logits) if self.rng is None else self.rng.choice(len(prob),p=prob))
            mode, trimmed, guards = portfolio.choices[j]
            path, lp = (portfolio,j), np.log(prob[j])
        else:
            mode, trimmed, guards, path, lp = structured_action(
                graph,public,timing,scores,self.rng,ablation=self.ablation)
        action = wire(snap,candidate,timing,mode,trimmed,guards,self.ablation)
        end = perf_counter_ns()
        self.history.append(dict(mode=MODES[mode],trim_count=len(trimmed),guard_count=len(guards),
                                 neural_ms=(net_end-graph_end)/1e6+score_ms, scorer_ms=score_ms,
                                 feature_ms=(graph_end-prep_end)/1e6,decode_ms=(end-net_end)/1e6-score_ms,
                                 total_ms=(end-start)/1e6))
        if self.record:
            self.trajectory.append((graph,path,lp,float(scores[-1])))
        return action

