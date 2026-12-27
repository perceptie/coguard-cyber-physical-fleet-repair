"""Sparse, typed, permutation-equivariant attention and structured action likelihoods."""
from dataclasses import dataclass
import io
import numpy as np
import torch
from torch import nn

from .actions import SUMMARY_DIM, ACTION_CONTEXT_DIM
from .graph_features import TASK_DIM, ROBOT_DIM, STATION_DIM, CONTEXT_DIM


@dataclass
class Batch:
    x: tuple
    context: torch.Tensor
    graph: tuple
    edges: torch.Tensor
    relation: torch.Tensor
    offsets: np.ndarray


def batch_graphs(graphs, device="cpu"):
    """Pack disconnected graphs without padding. Edges use type-local IDs in Graph."""
    lengths = np.array([[len(g.task), len(g.robot), len(g.station)] for g in graphs])
    offsets = np.vstack([np.zeros(3, dtype=int), lengths.cumsum(0)])
    totals = offsets[-1]
    bases = np.array([0, totals[0], totals[0] + totals[1]])
    def tensor(a):
        return torch.as_tensor(a, device=device)
    def join(arrays, axis=0):
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=axis)
    x = tuple(tensor(join([getattr(g, k) for g in graphs])) for k in ("task", "robot", "station"))
    ids = tuple(tensor(np.repeat(np.arange(len(graphs)), lengths[:, k])) for k in range(3))
    edges, types = [], []
    for j, g in enumerate(graphs):
        base = offsets[j] + bases
        for rel, (e, a, b) in enumerate(((g.pred,0,0), (g.old,0,1), (g.new,0,1), (g.site,0,2))):
            edge = e + base[[a,b], None]
            edges.extend((edge, edge[::-1]))
            types.extend((np.full(edge.shape[1], 2*rel), np.full(edge.shape[1], 2*rel+1)))
    return Batch(x, tensor(np.stack([g.context for g in graphs])), ids,
                 tensor(np.concatenate(edges, axis=1)), tensor(np.concatenate(types)), offsets)


def segment_sum(x, ids, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, ids, x)


class DotAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.width = heads, d // heads
        self.qkv = nn.Linear(d, 3*d)
        self.key_bias = nn.Parameter(torch.empty(8, heads, self.width))
        self.value_gate = nn.Parameter(torch.ones(8, heads, self.width))
        self.value_bias = nn.Parameter(torch.zeros(8, heads, self.width))
        nn.init.normal_(self.key_bias, std=0.1)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.Linear(d,d))
        self.last = nn.LayerNorm(d)

    def forward(self, x, edges, relation):
        n = x.shape[0]
        q, k, v = self.qkv(x).view(n,3,self.heads,self.width).unbind(1)
        source, target = edges
        score = ((k[source] + self.key_bias[relation]) * q[target]).sum(-1) * self.width**-.5
        index = target[:,None].expand_as(score)
        maxima = score.new_full((n,self.heads), -torch.inf)
        maxima.scatter_reduce_(0, index, score.detach(), reduce="amax")
        weights = (score - maxima[target]).exp()
        weights = weights / segment_sum(weights, target, n)[target]
        messages = (v[source] * self.value_gate[relation] + self.value_bias[relation]) * weights[:,:,None]
        x = self.norm(x + self.out(segment_sum(messages, target, n).reshape_as(x)))
        return self.last(x + self.ff(x))


class TypedAttention(nn.Module):
    """Four-head additive GAT with relation-specific query, key, and value parameters."""
    def __init__(self,d,heads):
        super().__init__()
        self.heads,self.width = heads,8
        self.project = nn.Linear(d,heads*(2+self.width))
        self.query_gate = nn.Parameter(torch.ones(8,heads))
        self.key_gate = nn.Parameter(torch.ones(8,heads))
        self.relation_bias = nn.Parameter(torch.zeros(8,heads))
        self.value_gate = nn.Parameter(torch.ones(8,heads,self.width))
        self.value_bias = nn.Parameter(torch.zeros(8,heads,self.width))
        nn.init.normal_(self.relation_bias,std=.12)
        self.out = nn.Linear(heads*self.width,d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,d))
        self.last = nn.LayerNorm(d)

    def forward(self,x,edges,relation):
        n = x.shape[0]
        query,key,value = self.project(x).split((self.heads,self.heads,self.heads*self.width),dim=-1)
        source,target = edges[0],edges[1]
        q = query.index_select(0,target) * self.query_gate.index_select(0,relation)
        k = key.index_select(0,source) * self.key_gate.index_select(0,relation)
        logits = nn.functional.leaky_relu(q+k+self.relation_bias.index_select(0,relation),.15)
        weights = logits.clamp(-16,16).exp()
        weights = weights / segment_sum(weights,target,n).index_select(0,target)
        message = value.index_select(0,source).view(-1,self.heads,self.width)
        message = message*self.value_gate.index_select(0,relation) + self.value_bias.index_select(0,relation)
        agg = segment_sum(message*weights.unsqueeze(-1),target,n)
        x = self.norm(x+self.out(agg.flatten(1)))
        return self.last(x+self.ff(x))


@dataclass
class Output:
    mode: torch.Tensor
    trim: torch.Tensor
    stop: torch.Tensor
    guard_base: torch.Tensor
    guard_key: torch.Tensor
    task_query: torch.Tensor
    value: torch.Tensor
    batch: Batch
    tasks: torch.Tensor
    resources: torch.Tensor
    glimpse: torch.Tensor


class HGATGateNet(nn.Module):
    def __init__(self, d=128, heads=4, *, legacy=False):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(i,d) for i in (TASK_DIM,ROBOT_DIM,STATION_DIM))
        self.context = nn.Sequential(nn.Linear(CONTEXT_DIM,d), nn.GELU())
        attention = DotAttention if legacy else TypedAttention
        self.layers = nn.ModuleList(attention(d,heads) for _ in range(2))
        self.pool = nn.Sequential(nn.Linear(4*d,d), nn.LayerNorm(d), nn.GELU())
        self.mode = nn.Linear(d,4)
        self.value = nn.Linear(d,1)
        self.trim = nn.Linear(d,1)
        self.stop = nn.Linear(d,1)
        self.guard = nn.Linear(d,1)
        self.guard_key = nn.Linear(d,32)
        self.task_query = nn.Linear(d,32)
        self.register_buffer("mode_offset",torch.zeros(4))
        self.advantage = nn.Sequential(nn.Linear(4*d+CONTEXT_DIM+SUMMARY_DIM+ACTION_CONTEXT_DIM,64),
                                       nn.GELU(), nn.Linear(64,1))
        nn.init.normal_(self.advantage[-1].weight, std=.004)
        nn.init.zeros_(self.advantage[-1].bias)

    def one_graph(self, task_x, robot_x, station_x, context, edges, relation,padded=False):
        """Identical to a singleton batch. No batch membership tensors or per-type scatter means."""
        ctx = self.context(context)
        task = self.projections[0](task_x)+ctx
        robot = self.projections[1](robot_x)+ctx
        station = self.projections[2](station_x)+ctx
        x = torch.cat((task,robot,station))
        if padded:
            x = torch.cat((x,x.new_zeros(1,x.size(1))))
        for layer in self.layers:
            x = layer(x,edges,relation)
        if padded:
            x = x[:-1]
        t = task.size(0)
        r = robot.size(0)
        task,resources = x[:t],x[t:]
        global_node = self.pool(torch.cat((ctx,task.mean(0),resources[:r].mean(0),resources[r:].mean(0))))
        return (self.mode(global_node),self.trim(task).flatten(),self.stop(global_node),
                self.guard(resources).flatten(),self.guard_key(resources),self.task_query(task),self.value(global_node),task,resources,global_node)

    def forward(self, batch):
        ctx = self.context(batch.context)
        nodes = [proj(features) + ctx[ids] for proj, features, ids in
                 zip(self.projections, batch.x, batch.graph)]
        x = torch.cat(nodes)
        for layer in self.layers:
            x = layer(x, batch.edges, batch.relation)
        task, robot, station = x.split([len(y) for y in nodes])
        means = []
        for node, ids in zip((task,robot,station), batch.graph):
            if len(ctx) == 1:
                means.append(node.mean(0, keepdim=True))
            else:
                denom = segment_sum(torch.ones_like(node[:,:1]), ids, len(ctx))
                means.append(segment_sum(node,ids,len(ctx))/denom)
        global_node = self.pool(torch.cat([ctx,*means], -1))
        resources = torch.cat((robot,station))
        return Output(self.mode(global_node),self.trim(task).flatten(),self.stop(global_node).flatten(),
                      self.guard(resources).flatten(),self.guard_key(resources),self.task_query(task),
                      self.value(global_node).flatten(),batch,task,resources,global_node)


class InferenceModule(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,t,r,s,c,edges,relation):
        return self.model.one_graph(t,r,s,c,edges,relation)


@torch.inference_mode()
def export_inference(state):
    """Freeze the exact single-graph network once when saving. Shapes remain dynamic."""
    with torch.random.fork_rng(devices=[]):
        model = HGATGateNet(legacy="layers.0.qkv.weight" in state)
    model.load_state_dict(state)
    inputs = (torch.zeros(4,TASK_DIM),torch.zeros(3,ROBOT_DIM),torch.zeros(2,STATION_DIM),
              torch.zeros(CONTEXT_DIM),torch.tensor([[0,2,4,6],[4,7,0,1]]),torch.arange(4))
    module = torch.jit.freeze(torch.jit.trace(InferenceModule(model).eval(),inputs,check_trace=False))
    buffer = io.BytesIO()
    torch.jit.save(module,buffer)
    return buffer.getvalue()


def log_likelihood(out, paths):
    """Batch ragged categorical choices on GPU, including each feasible guard draw."""
    offsets = out.batch.offsets
    # A path item is (head, legal local indices, selected local index, uncovered tasks).
    groups, selected, owners = [], [], []
    indexes = [[] for _ in range(4)]
    positions = [[] for _ in range(4)]
    glimpse_tasks, glimpse_groups, guard_groups = [], [], []
    denom = []
    for b, path in enumerate(paths):
        nt, nr = offsets[b+1,:2] - offsets[b,:2]
        for head, options, choice, uncovered in path:
            if len(options) < 2:
                continue
            group, start = len(owners), len(groups)
            owners.append(b)
            selected.append(start + options.index(choice))
            groups.extend([group]*len(options))
            for j, item in enumerate(options):
                typ = head
                if head == 0:
                    idx = b*4+item
                elif head == 2 and item == -1:
                    typ, idx = 3,b
                elif head == 1:
                    idx = offsets[b,0]+item
                else:
                    idx = (offsets[b,1]+item if item < nr
                           else offsets[-1,1]+offsets[b,2]+item-nr)
                    guard_groups.append(len(denom))
                indexes[typ].append(idx)
                positions[typ].append(start+j)
            if head == 2:
                glimpse_tasks.extend(offsets[b,0]+i for i in uncovered)
                glimpse_groups.extend([len(denom)]*len(uncovered))
                denom.append(len(uncovered))
    def ix(a):
        return torch.as_tensor(a, device=out.mode.device, dtype=torch.long)
    if not groups:
        zero = out.value * 0
        return zero, zero
    guard_i = ix(indexes[2])
    guard_scores = out.guard_base[guard_i]
    if denom:
        query = segment_sum(out.task_query[ix(glimpse_tasks)], ix(glimpse_groups), len(denom))
        query = query / ix(denom)[:,None]
        guard_scores = guard_scores + (out.guard_key[guard_i]*query[ix(guard_groups)]).sum(-1) * 32**-.5
    values = (out.mode.flatten()[ix(indexes[0])],out.trim[ix(indexes[1])],guard_scores,out.stop[ix(indexes[3])])
    permutation = ix(sum(positions, []))
    logits = torch.zeros_like(torch.cat(values)).scatter(0, permutation, torch.cat(values))
    group = ix(groups)
    maximum = logits.new_full((len(owners),), -torch.inf)
    maximum.scatter_reduce_(0,group,logits.detach(),reduce="amax")
    shifted = logits - maximum[group]
    lp = shifted - segment_sum(shifted.exp(),group,len(owners)).log()[group]
    entropy = segment_sum(-lp.exp()*lp,group,len(owners))
    return (segment_sum(lp[ix(selected)],ix(owners),len(paths)),
            segment_sum(entropy,ix(owners),len(paths)))


TEMPERATURE = .025


def packed_actions(portfolios, offsets, device):
    """Map each local node index into the disconnected training batch."""
    sizes = [len(p.choices) for p in portfolios]
    owners = np.repeat(np.arange(len(sizes)), sizes)
    width = max(1, max(len(gs) for p in portfolios for _, _, gs in p.choices))
    guard = np.full((len(owners),width),-1,dtype=np.int64)
    trim = np.full(len(owners),-1,dtype=np.int64)
    start = np.cumsum([0,*sizes[:-1]])
    for b,p in enumerate(portfolios):
        nt,nr,_ = offsets[b+1]-offsets[b]
        for j,(_,tasks,resources) in enumerate(p.choices,start[b]):
            if tasks:
                trim[j] = offsets[b,0]+tasks[0]  # portfolio trims exactly one task
            for k,r in enumerate(resources):
                guard[j,k] = offsets[b,1]+r if r<nr else offsets[-1,1]+offsets[b,2]+r-nr
    def tensor(x):
        return torch.as_tensor(x,device=device)
    return tuple(map(tensor,(guard,trim,owners,start[owners],np.concatenate([p.summary for p in portfolios]),
                             np.concatenate([p.context for p in portfolios]))))


def score_candidates(model, tasks, resources, glimpse, context, packed):
    guards, trims, owners, anchor, summary, extra = packed
    mask = guards.ge(0)
    values = resources[guards.clamp_min(0)]
    count = mask.sum(1,keepdim=True)
    mean = (values * mask.unsqueeze(-1)).sum(1)/count.clamp_min(1)
    maxima = values.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(1).masked_fill(count.eq(0),0.)
    trimmed = tasks[trims.clamp_min(0)] * trims.ge(0).unsqueeze(-1)
    inputs = torch.cat((glimpse[owners],mean,maxima,trimmed,summary,context[owners],extra),dim=-1)
    q = model.advantage(inputs).flatten()+summary[:,:4] @ model.mode_offset
    return q-q[anchor]


def batch_advantages(model,out,portfolios):
    packed = packed_actions(portfolios,out.batch.offsets,out.value.device)
    scores = score_candidates(model,out.tasks,out.resources,out.glimpse,out.batch.context,packed)
    return scores.split([len(p.choices) for p in portfolios])
