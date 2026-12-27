"""Single observation boundary for logical, wireless and coupled motion."""
from coguard.simulator import initial_snapshot, simulate
from coguard.baselines import policy
from .lease_channel import Channel, ChannelFloor, run_floor

def run(public, private, controller, timing, seed, *, drop=None, lease="adaptive", motion=None, audit_bounds=False,
        reference_directory=None, topology=None):
    if lease=="naive_unbounded":
        from .instances_v2 import generate_instance, Timing
        from .lease_channel import unbounded_reference
        if (reference_directory is None or topology not in ("balanced","hub") or
                motion is not None or timing!=Timing() or controller!="naive_unbounded"):
            raise ValueError("archived unbounded control requires its matching controller, floor and timing")
        if (public, private)!=generate_instance(seed,"medium",topology):
            raise ValueError("unbounded reference does not match the supplied instance")
        return unbounded_reference(reference_directory,seed,topology,drop)
    if lease == "adaptive_lease_selective":
        lease="adaptive"
    elif lease=="adaptive_lease_opt":
        if getattr(controller,"variant",None)!="adaptive_lease_opt":
            raise ValueError("optimistic lease mode requires the k=0 policy")
        lease="adaptive"
    elif lease=="fixed_lease":
        lease=2.5
    hook = policy(controller) if isinstance(controller, str) else controller
    if drop is None and motion is None:
        if getattr(hook,"variant","").startswith("coguard2_zone"):
            from coguard.audit import audit_trace
            from coguard.simulator import Result
            from .zone_policy import ZonePolicy, ZoneFloor
            policy_hook=ZonePolicy(public,hook.layout,hook.model,hook.variant,hook.device,hook.seed)
            hook.zone=policy_hook
            floor=ZoneFloor(public,initial_snapshot(public),private.actual_durations,private.waves,policy_hook,timing)
            floor.run()
            metrics=audit_trace(public,Result(floor.events,{},[]),require_pairs=False)
            metrics["decisions"]=policy_hook.decisions
            return metrics
        return simulate(public, private, hook, timing, collect_pairs=False).metrics
    channel = Channel()
    if hasattr(hook, "set_channel"):
        hook.set_channel(channel, lease)
    if motion is None:
        floor = ChannelFloor(public, initial_snapshot(public), private.actual_durations,
                             private.waves, hook, timing)
    else:
        from .coupled_motion import make_floor
        floor = make_floor(public, private, hook, timing, motion)
    floor.arm_channel(seed, 0. if drop is None else drop, lease, channel)
    floor.audit_bounds=audit_bounds
    result = run_floor(floor, private)
    if audit_bounds:
        result["bound_audit"]=dict(floor.bound_counts)
    result["makespan"] = max(floor.finishes)
    if motion is not None:
        physical = floor.traffic.audit(floor.now)
        physical["traffic_deadlocks"] = int(bool(floor.traffic.legs))
        physical.pop("deadlocks", None)
        result.update(physical)
    return result
